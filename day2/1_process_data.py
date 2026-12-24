#open the file and read and split it by lines
words = open("names.txt","r").read().splitlines()
print(words[:10])


#build word iterator
b={}
for w in words:
    chs = ["<S>"]+list(w)+["<E>"]
    for ch1,ch2 in zip(chs,chs[1:]):
        bigram = (ch1,ch2)
        b[bigram] = b.get(bigram,0)+1  #to implement counting
        # print(ch1,ch2)
print(b[('a', '<E>')])
processed_b = sorted(b.items(),key=lambda kv:-kv[1] )
print(processed_b[:10])