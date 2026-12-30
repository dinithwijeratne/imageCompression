import numpy as np 
import matplotlib.pyplot as plt 

def load_grayscale(path):
    img = np.asarray(plt.imread(path), dtype=np.float64)

    if img.ndim == 3:                       # color image
        img = img[:, :, :3]                 # drop an alpha channel if present
        weights = np.array([0.2126, 0.7152, 0.0722])   # R, G, B
        img = img @ weights                 # weighted sum -> 2-D

    if img.max() > 1.0:                      # 0..255 images -> 0..1
        img = img / 255.0

    return img                               # shape (m, n)

def SVD(A): 
    At_A = A.T @ A 
    E2, V_t = np.linalg.eigh(At_A)
    normV = V_t / np.linalg.norm(V_t)  
    E = np.sqrt(E2)
    U = (A @ V_t) / E
    U = U[:, ::-1]
    E = E[::-1]
    V_t = V_t[:, ::-1]
    return U, np.diag(E), V_t.T 


if __name__ == "__main__":
    # Swap in your own file name here.
    A = load_grayscale("jubba.png")
    print("Loaded grayscale matrix with shape:", A.shape)
    
    U, E, V_t = SVD(A) 
    print(np.allclose(A, U@E@V_t, atol=1e-9)) 
    fig, ax = plt.subplots(1,3,figsize=(12, 4))
    
    ax[0].semilogy(E)
    ax[0].set_title("Singular Value Spectrum")
    ax[0].set_xlabel("Index")
    ax[0].set_ylabel("Singular Value (log scale)")
    

    for k in range(0,np.shape(U)[1], 50): 
        A_k = U[:, :k] @ E[:k, :k] @ V_t[:k, :] 
        relativeError = (np.linalg.norm(A - A_k)) / np.linalg.norm(A) 

        young = np.sqrt(np.sum(E[k:, k:]**2)) / np.linalg.norm(A)
        ax[1].plot(k, relativeError, marker='o')
        ax[1].plot(k, young, marker='+') 
        ax[1].set_title("relativeError v rank overlayed with Young") 
        ax[1].set_ylim(0, .15) 
        print(k)
#    ax[1].imshow(A_2, cmap='gray') 
#    ax[1].set_title("Original Image")
    k = 100 
    m = np.shape(A)[0] 
    n = np.shape(A)[1] 

    ax[2].imshow(U[:, :k] @ E[:k, :k] @ V_t[:k, :], cmap = 'gray') 
    ax[2].set_title("Image Compressed up to Rank 100") 
    storageRatio = m*n / (k*(m+n+1)) # Storage Ratio of how much we kept 
    print(f"Storage Ratio: {storageRatio}") 
    plt.show() 

