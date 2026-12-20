import math

class Value:
    def __init__(self,data,_children=(),_opt=""): #default value of _children is empty tuple
        self.data=data
        self._prev=set(_children)
        self.opt=_opt
        self.grad=0.0 #default value of gradient is 0.0
        self._backward=lambda:None

    def __repr__(self):
        return f"Value(data={self.data})"
    def __add__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        out=Value(self.data+other.data,(self,other),"+")
        def _backward():
            self.grad+=1.0*out.grad
            other.grad+=1.0*out.grad
        out._backward=_backward
        return out
    def __radd__(self,other):
        return self+other
    def __mul__(self,other):
        other = other if isinstance(other,Value) else Value(other)
        out=Value(self.data*other.data,(self,other),"*")
        def _backward():
            self.grad+=other.data*out.grad
            other.grad+=self.data*out.grad
        out._backward=_backward
        return out
    def __rmul__(self,other):
        return self*other

    def __truediv__(self,other):
        return self*(other**-1)
    def __pow__(self,other):
        assert isinstance(other,(int,float)),"Only supporting int or float powers"
        out = Value(self.data**other,(self,),f"**{other}")
        def _backward():
            self.grad+=other*(self.data**(other-1))*out.grad
        out._backward=_backward
        return out
    def __neg__(self):
        return self*(-1)
    def __sub__(self,other):
        return self+(-other)
    
    
    # activation function
    def tanh(self):
        x=self.data
        t=(math.exp(2*x)-1)/(math.exp(2*x)+1)
        out=Value(t,(self, ),_opt="tanh")
        def _backward():
            self.grad+=(1-t**2)*out.grad
        out._backward=_backward
        return out
    def exp(self):
        x=self.data
        out=Value(math.exp(x),(self,),_opt="exp")
        def _backward():
            self.grad+=out.data*out.grad
        out._backward=_backward
        return out
    def backward(self):
        topo=[]
        visited=set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
            topo.append(v)
            build_topo(self)
        self.grad=1.0
        #now is the backward pass
        for node in reversed(topo):
            node._backward()

a=Value(2.0)
b=Value(4.0)
c=a/b
print(c)
c.backward()
print(a.grad,b.grad) #b.grad is the same as its derivative, a/b = a*b**(-1), so b.grad = -a*b**(-2)