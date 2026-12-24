import torch
'''
learn basic knowledge of tensor
a = torch.zeros((3,5),dtype=torch.int32)
print(a)
a[1,3]+=1
print(a)
'''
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
print(stoi)


#build word iterator
for w in words:
    chs = ["."]+list(w)+["."]
    for ch1,ch2 in zip(chs,chs[1:]):
       ix1 = stoi[ch1] 
       ix2 = stoi[ch2]
       N[ix1,ix2]+=1

print(N[0])

