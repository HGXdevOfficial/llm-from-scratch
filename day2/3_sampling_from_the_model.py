import torch
#open the file and read and split it by lines
words = open("names.txt","r").read().splitlines()
print(words[:10])



#build a 2d tensor  27*27 (26 characters and .)
#the tensor type is int32,so we need a mapping to map characters to int
N = torch.zeros((27,27),dtype=torch.int32)
#use set to make a~z
chars = sorted(list(set("".join(words))))
 #use enumerate to iterator over the integer index and the actual element
stoi = {s:i+1 for i,s in enumerate(chars)} 
#manually set <S> and <E>
stoi["."]=0 #to offset all the other letters off

itos = {i:s for s,i in stoi.items()}


#build word iterator
for w in words:
    chs = ["."]+list(w)+["."]
    for ch1,ch2 in zip(chs,chs[1:]):
       ix1 = stoi[ch1] 
       ix2 = stoi[ch2]
       N[ix1,ix2]+=1

print(N[0])
#build a probability vector
p = N[0].float()
p = p/p.sum()
print(p)
#my learn process
# g = torch.Generator().manual_seed(2147483647)
# p= torch.rand(3,generator=g)
# p = p/p.sum()
# print(p)
# samplep = torch.multinomial(p,num_samples=20,replacement=True,generator=g)
# print(samplep)

g = torch.Generator().manual_seed(2147483647)
ix = torch.multinomial(p,num_samples=1,replacement=True,generator=g).item()
# print(itos[ix])

#now we can use a loop to generate a name!!!
g = torch.Generator().manual_seed(1314520)

out = []
for i in range(10):
    ix = 0
    while True:
        p=N[ix].float()
        p = p/p.sum()
        ix = torch.multinomial(p,num_samples=1,replacement=True,generator=g).item()
        out.append(itos[ix])
        if ix==0:
            break
print(''.join(out))