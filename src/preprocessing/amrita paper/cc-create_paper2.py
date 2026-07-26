#to create C-C dataset with diff 01110
import random
import numpy as np
import pandas as pd
#import BitVector
import array as arr
import numpy as np
import csv

def rotr(val, r):
    return (val >> r) | ((val & (1<<r)-1) << (64-r))

def printstate(S, description=""):
    
    print(" " + description)
    p=[hex(s) for s in S]
    print(p)


def bytes_to_hex(b):
    return b.hex()
debugpermutation=False
def ToBinary(n):
    b=bin(n).replace("0b", "")
    if (len(b) < 64):
        b=b.zfill(64)
    return b

def ascon_permutation(S, rounds=1):
    """
    Ascon core permutation for the sponge construction - internal helper function.
    S: Ascon state, a list of 5 64-bit integers
    rounds: number of rounds to perform
    returns nothing, updates S
    """
    assert(rounds <= 12)
    if debugpermutation: printstate(S,"permutation input:")
    for r in range(12-rounds, 12):
        #print("round=",r)
        if r==3:
            break
        else:
        # --- add round constants ---
            S[2] ^= (0xf0 - r*0x10 + r*0x1)
            if debugpermutation: printstate(S, "round constant addition:")
        # --- substitution layer ---
            S[0] ^= S[4]
            S[4] ^= S[3]
            S[2] ^= S[1]
            T = [(S[i] ^ 0xFFFFFFFFFFFFFFFF) & S[(i+1)%5] for i in range(5)]
            for i in range(5):
                S[i] ^= T[(i+1)%5]
            S[1] ^= S[0]
            S[0] ^= S[4]
            S[3] ^= S[2]
            S[2] ^= 0XFFFFFFFFFFFFFFFF #similar to taking negation
            if debugpermutation: printstate(S, "substitution layer:")
        # --- linear diffusion layer ---
            S[0] ^= rotr(S[0], 19) ^ rotr(S[0], 28)
            S[1] ^= rotr(S[1], 61) ^ rotr(S[1], 39)
            S[2] ^= rotr(S[2],  1) ^ rotr(S[2],  6)
            S[3] ^= rotr(S[3], 10) ^ rotr(S[3], 17)
            S[4] ^= rotr(S[4],  7) ^ rotr(S[4], 41)
            if debugpermutation: printstate(S, "linear diffusion layer:")

def createdataset(ASCON_ROUNDS):
    P1 = [0, 0, 0, 0, 0]
    P2 = [0, 0, 0, 0, 0]
    file1 = open('CCdataset-new-4.csv', 'w+',newline ='')
    file2 = open('CClabel-new-4.csv', 'w+', newline='')
    #file3 = open('PP-set-for-CC-4-testsample.csv', 'w+', newline='')
    
    #code for plain text cipher storing in exc el
    
    write1 = csv.writer(file1)
    write2 = csv.writer(file2)

    for i in range(10000):
        print("i=", i)
        Y = random.randint(0, 1)
        if Y == 1:
            for j in range(len(P1)):
                p1 = random.getrandbits(64)
                P1[j] = p1
                P2[j] = p1
            P2[0] = P2[0] ^ int('1000000000000000000000000000000000000000000000000000000000000000',2)

            #p1 = [ToBinary(s) for s in P1]
            #p2 = [ToBinary(s) for s in P2]
            #print(p1)
            #print(p2)

            ascon_permutation(P1, rounds=ASCON_ROUNDS)
            ascon_permutation(P2, rounds=ASCON_ROUNDS)
            c1 = [ToBinary(s) for s in P1]
            c2 = [ToBinary(s) for s in P2]
            W=c1[0]+c1[1]+c1[2]+c1[3]+c1[4]+c2[0]+c2[1]+c2[2]+c2[3]+c2[4]
        else:
            for j in range(len(P1)):
                p1 = random.getrandbits(64)
                P1[j] = p1
                p2 = random.getrandbits(64)
                P2[j] = p2
            
            #p1 = [ToBinary(s) for s in P1]
            #p2 = [ToBinary(s) for s in P2]
            #print(p1)
            #print(p2)

            ascon_permutation(P1, rounds=ASCON_ROUNDS)
            ascon_permutation(P2, rounds=ASCON_ROUNDS)
            c1 = [ToBinary(s) for s in P1]
            c2 = [ToBinary(s) for s in P2]
            W=c1[0]+c1[1]+c1[2]+c1[3]+c1[4]+c2[0]+c2[1]+c2[2]+c2[3]+c2[4]
        #print(W)
        write1.writerow([W])
        write2.writerow([Y])
    """

    for i in range(1000000):
        print("i=", i)
        Y = random.randint(0, 1)
        if Y == 1:
            for j in range(len(P1)):
                p1 = random.getrandbits(64)
                if j==0:
                    p2 = p1 ^ int("1000000000000000000000000000000000000000000000000000000000000000",2)
                else:
                    p2=p1
                P1[j]=p1
                P2[j]=p2

            # print(P1)
            p1 = [ToBinary(s) for s in P1]
            print("p1=",p1)
            ascon_permutation(P1, rounds=12)
            c1 = [ToBinary(s) for s in P1]

            p2 = [ToBinary(s) for s in P2]
            print("p2=", p2)
            W = p1[0] + p1[1] + p1[2] + p1[3] + p1[4] + p2[0] + p2[1] + p2[2] + p2[3] + p2[4]
            ascon_permutation(P2, rounds=12)
            c2 = [ToBinary(s) for s in P2]
            print("c1=",c1)
            print("c2=", c2)
            W1 = c1[0] + c1[1] + c1[2] + c1[3] + c1[4]+c2[0] + c2[1] + c2[2] + c2[3] + c2[4]
        else:

            for j in range(len(P1)):
                p1 = random.getrandbits(64)
                P1[j] = p1
                p2 = random.getrandbits(64)
                P2[j] = p2
            p1 = [ToBinary(s) for s in P1]
            print("p1=", p1)
            ascon_permutation(P1, rounds=12)

            c1 = [ToBinary(s) for s in P1]

            p2 = [ToBinary(s) for s in P2]
            print("p2=", p2)
            W = p1[0] + p1[1] + p1[2] + p1[3] + p1[4] + p2[0] + p2[1] + p2[2] + p2[3] + p2[4]
            ascon_permutation(P2, rounds=12)
            c2 = [ToBinary(s) for s in P2]
            # print(c1)
            W1 = c1[0] + c1[1] + c1[2] + c1[3] + c1[4]+c2[0] + c2[1] + c2[2] + c2[3] + c2[4]

        #print(W)
        write1 = csv.writer(file1)
        write1.writerows([W1])
        #write1.writerows([W2])
        write2 = csv.writer(file2)
        write2.writerows(str(Y))
        write3 = csv.writer(file3)
        write3.writerows([W])
"""
    file1.close()
    file2.close()
    #file3.close()


createdataset(ASCON_ROUNDS=4)