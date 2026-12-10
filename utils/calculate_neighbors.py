import os
import numpy as np
import scipy.sparse
import scipy.linalg
import scipy.io
import h5py

def pdist2(X, Y, metric):
    metric = metric.lower()
    if metric == "sqeuclidean":
        X = X.astype("float64")
        Y = Y.astype("float64")
        nx = X.shape[0]
        ny = Y.shape[0]
        XX = np.tile((X ** 2).sum(1), (ny, 1)).T
        YY = np.tile((Y ** 2).sum(1), (nx, 1))
        XY = X.dot(Y.T)
        sqeuc = XX + YY - 2 * XY

        return np.clip(sqeuc, 0, np.inf)
  
    elif metric == "hamming":
        hashbits = X.shape[1]
        Xint = (2 * X.astype("int8")) - 1
        Yint = (2 * Y.astype("int8")) - 1
        hamdis = hashbits - ((hashbits + Xint.dot(Yint.T)) / 2)
        return hamdis
    else:
        raise ValueError(f"Unsupported Metric: {metric}")

def ZZ(data, anchors, nnanchors, sigma):
    n = data.shape[0]
    m = anchors.shape[0]
    
    sqdist = pdist2(data, anchors, "sqeuclidean")
    val = np.zeros((n, nnanchors))
    pos = np.zeros((n, nnanchors), dtype=int)
    
    for i in range(nnanchors):
        pos[:,i] = np.argmin(sqdist, 1)
        val[:,i] = sqdist[np.arange(n), pos[:,i]]
        sqdist[np.arange(n), pos[:, i]] = np.inf    
    
    if sigma is None:
        dist = np.sqrt(val[:, nnanchors - 1])
        sigma = np.mean(dist) / np.sqrt(2)
    
    c = 2 * (sigma ** 2) # bandwidth parameter
    exponent = -val / c       # exponent of RBF kernel
    shift = np.amin(exponent, 1, keepdims=True)
    denom = np.log(np.sum(np.exp(exponent - shift), 1, keepdims=True)) + shift
    val = np.exp(exponent - denom)
    
    Z = np.zeros((n,m), dtype="float32")
    for i in range(nnanchors):
        Z[np.arange(n), pos[:, i]] = val[:, i]
    
    return Z, sigma, pos

def get_neighbor(data, anchors, nnanchors):
    sqdist = pdist2(data, anchors, "sqeuclidean")
    pos = np.zeros((data.shape[0], nnanchors), dtype=int)
    for i in range(nnanchors):
        pos[:, i] = np.argmin(sqdist, 1)
        sqdist[np.arange(data.shape[0]), pos[:, i]] = np.inf
    return pos
