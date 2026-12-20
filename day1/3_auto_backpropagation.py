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
            # = will overwrite the grad, so we need to use += to accumulate the gradient
            # self.grad=1.0*out.grad
            # other.grad=1.0*out.grad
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
    # activation function
    def tanh(self):
        x=self.data
        t=(math.exp(2*x)-1)/(math.exp(2*x)+1)
        out=Value(t,(self, ),_opt="tanh")
        def _backward():
            self.grad+=(1-t**2)*out.grad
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

# inputs x1,x2
x1=Value(2.0)
x2=Value(0.0)
# weights w1,w2
w1=Value(-3.0)
w2=Value(1.0)
#bias of neruron
b=Value(6.7)
#x1w1+x2w2+b
x1w1=x1*w1
x2w2=x2*w2
x1w1x2w2=x1w1+x2w2
n=x1w1x2w2+b
output=n.tanh()

# output.grad=1.0
# output._backward()
# print(n.grad) #prints 0.6347395899824584   the same as (1-tanh^2)*1.0


#written in the Value
'''
#to automactically compute the gradirents,we need a topo first.This is to safeguard the order of the backward pass. 
topo=[]
visited=set()
def build_topo(v):
    if v not in visited:
        visited.add(v)
        for child in v._prev:
            build_topo(child)
        topo.append(v)
build_topo(output)
print(topo) #prints [Value(data=2.0), Value(data=-3.0), Value(data=0.0), Value(data=1.0), Value(data=

#now is the backward pass
for node in reversed(topo):
    node._backward()
print(x1.grad) #the same as the output in manual_backpropagation_in_NN.py, prints -1.9042187699473752
'''

output.backward()
print(x1.grad) #the same as the output in manual_backpropagation_in_NN.py, prints -1.9042187699473752


