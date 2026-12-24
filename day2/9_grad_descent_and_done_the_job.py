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
for w in words:
    chs = ["."]+list(w)+["."]
    for ch1,ch2 in zip(chs,chs[1:]):
        ix1 = stoi[ch1] 
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)
xs=torch.tensor(xs)
ys=torch.tensor(ys)
print(f"共有{xs.nelement()}条数据")
g = torch.Generator().manual_seed(1314520111)
W= torch.randn((27,27),generator=g,requires_grad=True)  
#forward pass
xenc = torch.nn.functional.one_hot(xs,num_classes=27).float()
logits = xenc @ W #log-counts
counts = (logits).exp()
probs = counts / counts.sum(1,keepdim=True)  #counts.sum(1,keepdim=True) is a column vector
#vectorized every loss,then log them and plus,use mean() for average,the last use -
loss = -probs[torch.arange(xs.nelement()), ys].log().mean()
print(loss)
probs=None
#let's optimize
for k in range(300):
    #forward pass
    xenc = torch.nn.functional.one_hot(xs,num_classes=27).float()
    logits = xenc @ W #log-counts
    counts = (logits).exp()
    probs = counts / counts.sum(1,keepdim=True)  #counts.sum(1,keepdim=True) is a column vector
    # compute loss
    loss = -probs[torch.arange(xs.nelement()), ys].log().mean()
    print(f"第{k}次，loss为{loss.item()}")

    #backward pass
    W.grad = None #set t zero to the gradient
    loss.backward()

    #update 
    W.data += -80*W.grad

#sample from nn model
g = torch.Generator().manual_seed(1314520111)
for i in range(5):
    out = []
    ix = 0
    while True:
        ix = torch.multinomial(probs[ix],num_samples=1,replacement=True,generator=g).item()
        out.append(itos[ix])
        if ix ==0:
            break
    print("".join(out))
        
        