import math

class Value:
    def __init__(self,data,_children=(),_opt=""): #default value of _children is empty tuple
        self.data=data
        self._prev=set(_children)
        self.opt=_opt
        self.grad=0.0 #default value of gradient is 0.0

    def __repr__(self):
        return f"Value(data={self.data})"
    def __add__(self,other):
        return Value(self.data+other.data,(self,other),"+")
    def __mul__(self,other):
        return Value(self.data*other.data,(self,other),"*")

    # activation function
    def tanh(self):
        x=self.data
        t=(math.exp(2*x)-1)/(math.exp(2*x)+1)
        out=Value(t,(self, ),_opt="tanh")
        return out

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
print(output.data) #prints 0.6043677771171636
output.grad=1.0
n.grad=output.grad*(1-output.data**2)
print(n.grad) #prints 0.6347395899824584
#+ don't change the grad
x1w1x2w2.grad=n.grad*1.0
b.grad=n.grad*1.0
x1w1.grad=x1w1x2w2.grad*1.0
x2w2.grad=x1w1x2w2.grad*1.0
print(x1w1x2w2.grad,b.grad,x1w1.grad,x2w2.grad) #prints 0.6347395899824584 0.6347395899824584 0.6347395899824584 0.6347395899824584
#* changes the grad
x1.grad=w1.data*x1w1.grad
x2.grad=w2.data*x2w2.grad
w1.grad=x1.data*x1w1.grad
w2.grad=x2.data*x2w2.grad
print(x1.grad,x2.grad,w1.grad,w2.grad) #prints -1.9042187699473752 0.0 1.2694791799649168 0.0