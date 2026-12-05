"""Information criteria for supplied minimum chi-square values."""
import math

def criteria(chi2, k, n):
    if n <= 0 or k < 0: raise ValueError('Invalid counts')
    return chi2+2*k, chi2+k*math.log(n)

if __name__=='__main__':
    for name,chi2,k in [('LCDM',1663.7302731508707,9),('Viscous',1657.1014819746647,13)]:
        print(name,chi2,*criteria(chi2,k,1878))
