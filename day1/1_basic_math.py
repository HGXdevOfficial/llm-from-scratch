import math
import numpy as np 
import matplotlib.pyplot as plt
def f(x):
    return x**2 + 2*x + 1
xs = np.arange(-5,5,0.25)
ys=f(xs)
plt.plot(xs,ys)


#偏导
h=0.000001
a=2.0
b=-3.0
c=3
d1=a*b+c
d2=(a+h)*b+c
print("slope",(d2-d1)/h) #prints b=-3.0

#to store data in neural network
class Value:
    def __init__(self,data,_children=(),_opt=""): #default value of _children is empty tuple
        self.data=data
        self._prev=set(_children)
        self.opt=_opt

    def __repr__(self):
        return f"Value(data={self.data})"
    def __add__(self,other):
        return Value(self.data+other.data,(self,other),"+")
    def __mul__(self,other):
        return Value(self.data*other.data,(self,other),"*")
a = Value(2.0)
b = Value(-3.0)
print(a+b)
print((a+b)._prev,(a+b).opt)

#now is the time to implement backpropagation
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
a = Value(2.0)
b = Value(-3.0)
c=a*b+b
b.grad = a.data
h=0.001
c1=Value(a.data+h)*b+b
print((c1.data-c.data)/h) #prints b=-3.0000000000001137 = b   it's floating point error,don't worry about it