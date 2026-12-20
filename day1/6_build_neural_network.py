import math
import random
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
class Neural:
    def __init__(self,nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))

    def __call__(self,x):
        #use zip to iterate through w and x together
        iterable = zip(self.w,x)
        # print("iterable:",list(iterable))
        act = sum((wi*xi for wi,xi in iterable),self.b)
        # print("act:",act)
        out = act.tanh()
        return out
class Layer:
    def __init__(self,nin,nout):
        self.neurons = [Neural(nin) for _ in range(nout)]
    def __call__(self,x):
        #each neuron in the layer will compute its output based on the input x
        out = [n(x) for n in self.neurons]
        return out[0] if len(out)==1 else out #if the layer has only one neuron,return its list's element.
class MLP:
    def __init__(self,nin,nouts):
        sz=[nin]+nouts
        self.layers = [Layer(sz[i],sz[i+1]) for i in range(len(nouts))]
    def __call__(self,x):
        for layer in self.layers:
            x = layer(x)  #This will overwrite x with the output of the current layer, which will be the input for the next layer
    
        return x

x = [2.0,3.0,-1.0]
#每一个神经元都通过输入x计算出一个输出，最终输出是一个列表，包含每个神经元的输出
n=MLP(len(x),[4,4,1])
print(n(x))