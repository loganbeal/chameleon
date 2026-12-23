# -*- coding: utf-8 -*-
import numbers
import numpy as np

"""This class enables operator overloading for turning python equations into
an AST / flat list of operations (and lazily into strings when needed for .apm
files). Each variable type inherits this class. Operations done on an instance
of this class return a new instance to enable chained operations."""


def _unwrap(node):
    while isinstance(node, GK_Value):
        node = node.value
    return node


def _try_float(val):
    """Return float(val) if val is a numeric scalar (Python or NumPy), else None."""
    if isinstance(val, (bool, int, float, numbers.Real, np.number, np.bool_)):
        return float(val)
    if isinstance(val, np.ndarray) and val.ndim == 0:
        return float(val)
    return None


def _resolve_child(child, ops, memo):
    child = _unwrap(child)
    if isinstance(child, GK_Operators):
        return memo[id(child)]
    num = _try_float(child)
    if num is not None:
        idx = len(ops)
        ops.append(('num', num))
        return idx
    if isinstance(child, str) and child.isidentifier():
        idx = len(ops)
        ops.append(('name', child))
        return idx
    raise TypeError('Unsupported AST operand: ' + repr(child))


def _flatten_into(root, ops, memo):
    """Iteratively append operations for `root` to `ops` in topological order
    (children strictly precede parents). Shared subexpression objects are emitted
    once. Returns the integer index of `root` in `ops`."""
    stack = [(root, False)]
    while stack:
        node, ready = stack.pop()
        node = _unwrap(node)
        if not isinstance(node, GK_Operators):
            continue
        nid = id(node)
        if nid in memo:
            continue
        ast = node.__dict__.get('_ast')
        if ast is None:
            name = node.name
            idx = len(ops)
            if isinstance(name, str) and name.isidentifier():
                ops.append(('name', name))
            else:
                raise ValueError('Leaf GK_Operators name must be a valid identifier, got ' + repr(name))
            memo[nid] = idx
            continue
        tag = ast[0]
        if tag == 'deriv':
            idx = len(ops)
            ops.append(('deriv', ast[1]))
            memo[nid] = idx
        elif tag == 'num':
            idx = len(ops)
            ops.append(('num', float(ast[1])))
            memo[nid] = idx
        elif tag == 'neg':
            if not ready:
                stack.append((node, True))
                stack.append((ast[1], False))
            else:
                a = _resolve_child(ast[1], ops, memo)
                idx = len(ops)
                ops.append(('neg', a))
                memo[nid] = idx
        elif tag == 'call':
            if not ready:
                stack.append((node, True))
                stack.append((ast[2], False))
            else:
                a = _resolve_child(ast[2], ops, memo)
                idx = len(ops)
                ops.append(('call', ast[1], a))
                memo[nid] = idx
        elif tag == 'bin':
            if not ready:
                stack.append((node, True))
                stack.append((ast[3], False))
                stack.append((ast[2], False))
            else:
                a = _resolve_child(ast[2], ops, memo)
                b = _resolve_child(ast[3], ops, memo)
                idx = len(ops)
                ops.append((ast[1], a, b))
                memo[nid] = idx
        elif tag == 'rel':
            if not ready:
                stack.append((node, True))
                stack.append((ast[3], False))
                stack.append((ast[2], False))
            else:
                a = _resolve_child(ast[2], ops, memo)
                b = _resolve_child(ast[3], ops, memo)
                idx = len(ops)
                ops.append(('rel', ast[1], a, b))
                memo[nid] = idx
        else:
            raise ValueError('Unknown AST tag: ' + repr(tag))
    return _resolve_child(root, ops, memo)


class GK_Operators:
    """"""
    count = 0

    def __init__(self, name, value=None):
        if name is None:
            self.NAME = 'i'+str(GK_Operators.count)
            GK_Operators.count += 1
        else:
            self.NAME = name

        self.VALUE = GK_Value(value)
        self._ast = None

    @classmethod
    def _expr(cls, ast):
        """Construct a compound AST expression without string formatting."""
        obj = object.__new__(cls)
        obj._ast = ast
        return obj

    @classmethod
    def _call(cls, func_name, arg):
        """Construct an elementary function call AST node."""
        return cls._expr(('call', func_name, arg))

    @classmethod
    def _as_expr(cls, val):
        """Convert a value (GK_Operators, scalar, or string) to a GK_Operators AST node."""
        val = _unwrap(val)
        if isinstance(val, GK_Operators):
            return val
        num = _try_float(val)
        if num is not None:
            return cls._expr(('num', num))
        return cls(str(val))

    def to_ops(self):
        """Serialize this expression into a flat topological operation list."""
        ops = []
        memo = {}
        root = _flatten_into(self, ops, memo)
        return {'ops': ops, 'root': root}

    def to_equation_ops(self):
        """Serialize this equation/inequality into a flat operation list with lhs, rel, rhs."""
        ast = self.__dict__.get('_ast')
        ops = []
        memo = {}
        if ast is not None and ast[0] == 'rel':
            lhs = _flatten_into(ast[2], ops, memo)
            rhs = _flatten_into(ast[3], ops, memo)
            return {'ops': ops, 'lhs': lhs, 'rel': ast[1], 'rhs': rhs}
        root = _flatten_into(self, ops, memo)
        return {'ops': ops, 'lhs': root, 'rel': None, 'rhs': 0}

    def _render_str(self):
        """Iteratively format this AST as a GEKKO expression string (lazy; only used when
        str() or .name is requested, e.g. for APMonitor .apm files or display)."""
        rendered = {}
        stack = [(self, False)]

        def _get(child):
            if isinstance(child, GK_Operators):
                return rendered[id(child)]
            return str(child)

        while stack:
            node, ready = stack.pop()
            if not isinstance(node, GK_Operators):
                continue
            nid = id(node)
            if nid in rendered:
                continue
            d = node.__dict__
            if 'NAME' in d:
                rendered[nid] = d['NAME']
                continue
            if 'name' in d:
                rendered[nid] = d['name']
                continue
            ast = d.get('_ast')
            if ast is None:
                rendered[nid] = ''
                continue
            tag = ast[0]
            if tag == 'deriv':
                rendered[nid] = '$' + ast[1]
            elif tag == 'num':
                rendered[nid] = str(ast[1])
            elif tag == 'neg':
                if not ready:
                    stack.append((node, True))
                    stack.append((ast[1], False))
                else:
                    rendered[nid] = '(-' + _get(ast[1]) + ')'
            elif tag == 'call':
                if not ready:
                    stack.append((node, True))
                    stack.append((ast[2], False))
                else:
                    rendered[nid] = ast[1] + '(' + _get(ast[2]) + ')'
            elif tag == 'rel':
                if not ready:
                    stack.append((node, True))
                    stack.append((ast[3], False))
                    stack.append((ast[2], False))
                else:
                    rendered[nid] = _get(ast[2]) + ast[1] + _get(ast[3])
            elif tag == 'bin':
                if not ready:
                    stack.append((node, True))
                    stack.append((ast[3], False))
                    stack.append((ast[2], False))
                else:
                    op, left, right = ast[1], ast[2], ast[3]
                    sl, sr = _get(left), _get(right)
                    if op in ('+', '-'):
                        rendered[nid] = '(' + sl + op + sr + ')'
                    elif op == '/' and not isinstance(left, GK_Operators):
                        rendered[nid] = '(' + sl + '/' + sr + ')'
                    else:
                        rendered[nid] = '((' + sl + ')' + op + '(' + sr + '))'
            else:
                raise ValueError('Unknown AST tag: ' + repr(tag))
        return rendered[id(self)]

    def _ast_str_len(self):
        """Iteratively compute the formatted string length without allocating strings."""
        lengths = {}
        stack = [(self, False)]

        def _get(child):
            if isinstance(child, GK_Operators):
                return lengths[id(child)]
            return len(str(child))

        while stack:
            node, ready = stack.pop()
            if not isinstance(node, GK_Operators):
                continue
            nid = id(node)
            if nid in lengths:
                continue
            d = node.__dict__
            if 'NAME' in d:
                lengths[nid] = len(d['NAME'])
                continue
            if 'name' in d:
                lengths[nid] = len(d['name'])
                continue
            ast = d.get('_ast')
            if ast is None:
                lengths[nid] = 0
                continue
            tag = ast[0]
            if tag == 'deriv':
                lengths[nid] = 1 + len(ast[1])
            elif tag == 'num':
                lengths[nid] = len(str(ast[1]))
            elif tag == 'neg':
                if not ready:
                    stack.append((node, True))
                    stack.append((ast[1], False))
                else:
                    lengths[nid] = 3 + _get(ast[1])
            elif tag == 'call':
                if not ready:
                    stack.append((node, True))
                    stack.append((ast[2], False))
                else:
                    lengths[nid] = len(ast[1]) + 2 + _get(ast[2])
            elif tag == 'rel':
                if not ready:
                    stack.append((node, True))
                    stack.append((ast[3], False))
                    stack.append((ast[2], False))
                else:
                    lengths[nid] = _get(ast[2]) + len(ast[1]) + _get(ast[3])
            elif tag == 'bin':
                if not ready:
                    stack.append((node, True))
                    stack.append((ast[3], False))
                    stack.append((ast[2], False))
                else:
                    op, left, right = ast[1], ast[2], ast[3]
                    extra = 3 if (op in ('+', '-') or (op == '/' and not isinstance(left, GK_Operators))) else 7
                    lengths[nid] = extra + _get(left) + _get(right)
            else:
                raise ValueError('Unknown AST tag: ' + repr(tag))
        return lengths[id(self)]

    def __repr__(self):
        return self.name
    def __str__(self):
        return self.name
    def __len__(self):
        return len(self.value)
    def __getitem__(self,key):
        return self.value[key]
    #make attributes case in-sensitive for reading too
    # (this is inherited by variables and paramters)
    def __getattr__(self,name):
        d = self.__dict__
        upper = name.upper()
        if upper in d:
            return d[upper]
        lower = name.lower()
        if lower in d:
            return d[lower]
        if upper == 'NAME' and d.get('_ast') is not None:
            s = self._render_str()
            d['NAME'] = s
            return s
        if upper == 'VALUE' and d.get('_ast') is not None:
            v = GK_Value(None)
            d['VALUE'] = v
            return v
        raise AttributeError(name)
    #%%Operator overloading for building functions (AST nodes)
    #comparisons
    def __lt__(self,other): #less than
        return GK_Operators._expr(('rel', '<', self, other))
    def __le__(self,other): #less than or equal to
        return GK_Operators._expr(('rel', '<=', self, other))
    def __gt__(self,other): #greater than
        return GK_Operators._expr(('rel', '>', self, other))
    def __ge__(self,other): #greater than or equal to
        return GK_Operators._expr(('rel', '>=', self, other))
    def __eq__(self,other): #equal ==
        return GK_Operators._expr(('rel', '=', self, other))
    #math operators
    def __add__(self,other): # +
        return GK_Operators._expr(('bin', '+', self, other))
    def __sub__(self,other): # -
        return GK_Operators._expr(('bin', '-', self, other))
    def __pow__(self,other): # **
        return GK_Operators._expr(('bin', '^', self, other))
    def __div__(self,other): # /
        return GK_Operators._expr(('bin', '/', self, other))
    def __truediv__(self,other): # /
        return GK_Operators._expr(('bin', '/', self, other))
    def __mul__(self,other): # *
        return GK_Operators._expr(('bin', '*', self, other))
    def __neg__(self): #-x
        return GK_Operators._expr(('neg', self))
    def __pos__(self): #+x
        return self
    # reverse math
    def __radd__(self,other): # +
        return GK_Operators._expr(('bin', '+', other, self))
    def __rsub__(self,other): # -
        return GK_Operators._expr(('bin', '-', other, self))
    def __rpow__(self,other): # **
        return GK_Operators._expr(('bin', '^', other, self))
    def __rdiv__(self,other): # /
        return GK_Operators._expr(('bin', '/', other, self))
    def __rtruediv__(self,other): # /
        return GK_Operators._expr(('bin', '/', other, self))
    def __rmul__(self,other): # *
        return GK_Operators._expr(('bin', '*', other, self))
    #other
    def __abs__(self):
        return GK_Operators._expr(('call', 'abs', self))
    """
    object.__iadd__(self, other)
    object.__isub__(self, other)
    object.__imul__(self, other)
    object.__imatmul__(self, other)
    object.__itruediv__(self, other)
    object.__ifloordiv__(self, other)
    object.__imod__(self, other)
    object.__ipow__(self, other[, modulo])
    object.__ilshift__(self, other)
    object.__irshift__(self, other)
    object.__iand__(self, other)
    object.__ixor__(self, other)
    object.__ior__(self, other)
    object.__neg__(self)
    object.__pos__(self)
    object.__abs__(self)
    
    These work in principle but python ranks ^ quite low in the order of operations
    so it gets all funky
    def __xor__(self,other): # ^
        return GK_Operators('((' + str(self) + ')^(' + str(other) + '))')
    def __rxor__(self,other): # ^
        return GK_Operators('((' + str(other) + ')^(' + str(self) + '))')
    """

class GK_Intermediate(GK_Operators):
    def __init__(self, name, value=None):
        GK_Operators.__init__(self,name, value=None)
        
    def __repr__(self):
        return str(self.value) #'%s = %f' % (self.name, self.value)
    def __len__(self):
        return len(self.value)
    def __getitem__(self,key):
        return self.value[key]
     
      
class GK_Value(list):
    def __init__(self,value):
        if value is not None:
            self.change = True
            try:
                # value is a SV, CV, Var, Param
                value = value.value.value
            except:
                try:
                    # value is a GK_Value
                    value = value.value
                except:
                    # value is a number
                    pass
            self.value = value
        else:
            self.value = 0 #store default value without triggering change detection
            self.change = False
            
    def __repr__(self):
        return str(self.value)
    def __str__(self):
        return str(self.value)
    
    
    def __len__(self):
        return len(self.value)
    
    def __getitem__(self,key):
        return self.value[key]
    
    def __setattr__(self, name, value):
        if name == 'value':
            self.__dict__[name] = value
            self.__dict__['change'] = True
        elif name == 'change':
            self.__dict__['change'] = value
        else:
            raise Exception('Unrecognized property')
    
    def __setitem__(self,key,value):
        self.value[key] = value
        if self.change is False:
            self.__dict__['change'] = [key]
        elif isinstance(self.change,list): 
            self.__dict__['change'].append(key)
        else:
            pass
    
    def __array__(self, dtype=None, copy=None):
        # NumPy passes dtype as np.array(x, dtype=float) and, from NumPy 2,
        # copy. A new array is returned every time.
        if dtype is None:
            return np.array(self.value)
        return np.array(self.value, dtype=dtype)

    def __iter__(self):
        try:
            for v in self.value:
                yield v
        except:
            yield self.value
                  
    #%%Operator overloading for building functions
    #comparisons
    def __lt__(self,other): #less than
        return self.value < other
    def __le__(self,other): #less than or equal to
        return self.value <= other
    def __gt__(self,other): #greater than
        return self.value > other
    def __ge__(self,other): #greater than or equal to
        return self.value >= other
    def __eq__(self,other): #equal ==
        return self.value == other
    #math operators
    def __add__(self,other): # +
        return self.value + other
    def __sub__(self,other): # -
        return self.value - other
    def __pow__(self,other): # **
        return self.value ** other
    def __div__(self,other): # /
        return self.value / other
    def __truediv__(self,other): # /
        return self.value / other
    def __mul__(self,other): # *
        return self.value * other
    def __neg__(self): #-x
        return self.value*-1
    # reverse math    
    def __radd__(self,other): # +
        return other + self.value
    def __rsub__(self,other): # -
        return other - self.value
    def __rpow__(self,other): # **
        return other ** self.value
    def __rdiv__(self,other): # /
        return other / self.value
    def __rtruediv__(self,other): # /
        return other / self.value
    def __rmul__(self,other): # *
        return other * self.value
    #other
    def __abs__(self):
        return abs(self.value)
