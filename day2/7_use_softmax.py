import torch
words = open("names.txt","r").read().splitlines() #words is a string list

#build the mapping of stoi and itos
chars = sorted(list(set("".join(words))))
 #use enumerate to iterator over the integer index and the actual element
stoi = {s:i+1 for i,s in enumerate(chars)} 
stoi["."]=0 #to offset all the other letters off
itos = {i:s for s,i in stoi.items()}

#the training set
xs = []
ys = []

#build word iterator
for w in words[:1]:
    chs = ["."]+list(w)+["."]
    for ch1,ch2 in zip(chs,chs[1:]):
        ix1 = stoi[ch1] 
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)
xs=torch.tensor(xs)
ys=torch.tensor(ys)
print(xs)
print(ys)
#use one-hot encoding
#27 rows,and 1 column is 1 and others are 0 
xenc = torch.nn.functional.one_hot(xs,num_classes=27).float()
print(xenc)
#random 27x27 matrix as weights
W= torch.randn((27,27))  
# use @ to time xenc and W 
print(xenc@W)
logits = xenc @ W #log-counts
#THE SOFTMAX!
#use exp scaling them,exp:when x<0 ,the out is small and moving slowly,x>0,big and even infinit
counts = (logits).exp()
print(counts)
probs = counts / counts.sum(1,keepdim=True)  #counts.sum(1,keepdim=True) is a column vector
print(probs)
        
        