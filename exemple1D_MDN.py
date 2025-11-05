##CODE PYTHON POUR LA RESOLUTION D'UN PROBLEME INVERSE EN 1D EN UTILISANT UN MIXTURE DENSITY NETWORK

import sys

## Modules
import matplotlib.pyplot as plt
import numpy as np
import torch
import math
import torch.nn.functional as F #outils nécessaires pour construire et entraîner des RdN
import torch.optim as optim #algorithmes d'optimisation
from torch.autograd import Variable


## Données d'entrée

n = 1000
d = 1 #dim entrée (theta)
t = 1 #dim sortie (x)

# Probleme direct
x_train = np.random.uniform(0, 1, (n, d)).astype(np.float32) #astype(np.float32) pour être compatible avec PyTorch
noise = np.random.uniform(-0.1, 0.1, (n, d)).astype(np.float32)
y_train = x_train + 0.3 * np.sin(2 * np.pi * x_train) + noise

# Probleme inverse
x_train_inv = y_train
y_train_inv = x_train

# Données test
x_test = np.linspace(-0.1, 1.1, n).reshape(-1, 1).astype(np.float32)

# Dimensions
h = 20  #dimension couche cachée
k = 3  #nombre de gaussiennes
d_pi = k
d_sigmasq = k
d_mu = t * k

## Initialisation des paramètres (poids aléatoires)

# w1 = Variable(torch.rand(d, h) * np.sqrt(2 / (d + h)), requires_grad=True) #poids couche cachée, requires_grad=True pour pouvoir calculer les gradients avec backward() et maj des poids
# print("w1=", w1)
# print(len(w1),len(w1[0]))
#
# b1 = Variable(torch.zeros(1, h), requires_grad=True) #bias couche cachée
#
# w_pi = Variable(torch.randn(h, d_pi) * np.sqrt(2 / (d + h)), requires_grad=True)
# b_pi = Variable(torch.zeros(1, d_pi), requires_grad=True)
# print("w_pi=", w_pi)
# print(len(w_pi),len(w_pi[0]))
#
# w_sigmasq = Variable(torch.randn(h, d_sigmasq) * np.sqrt(2 / (d + h)), requires_grad=True)
# b_sigmasq = Variable(torch.zeros(1, d_sigmasq), requires_grad=True)
# print("w_sigmasq=",w_sigmasq)
# print(len(w_sigmasq),len(w_sigmasq[0]))
#
# w_mu = Variable(torch.randn(h, d_mu) * np.sqrt(2 / (d + h)), requires_grad=True)
# b_mu = Variable(torch.zeros(1, d_mu), requires_grad=True)
# print("w_mu=", w_mu)
# print(len(w_mu),len(w_mu[0]))


#random.seed()


## Initialisation des paramètres (poids fixes)

w1 = Variable(torch.tensor([[0.0350, 0.1277, 0.2434, 0.2362, 0.1873, 0.0139, 0.2672, 0.1892, 0.0324,
         0.0690, 0.2377, 0.0420, 0.2082, 0.2140, 0.1354, 0.0768, 0.1349, 0.2571,
         0.2200, 0.1106]]), requires_grad=True)
b1 = Variable(torch.zeros(1, h), requires_grad=True)
# print("w1=", w1)
# print(len(w1),len(w1[0]))

w_pi = Variable(torch.tensor([[ 0.2950,  0.2247,  0.1365],
        [-0.2759,  0.0974, -0.6368],
        [ 0.1928,  0.2166, -0.3656],
        [ 0.1348, -0.1671,  0.4094],
        [ 0.7568,  0.2492,  0.1578],
        [-0.2837,  0.2406, -0.1628],
        [ 0.5562,  0.0070,  0.1469],
        [ 0.3782, -0.1791, -0.1788],
        [-0.3004,  0.2591,  0.4873],
        [-0.0142,  1.0234, -0.2648],
        [-0.0293,  0.2774,  0.0042],
        [ 0.1198, -0.5648,  0.3665],
        [-0.1091,  0.2353, -0.0097],
        [ 0.2476,  0.3443, -0.0088],
        [-0.5446, -0.1019, -0.0038],
        [-0.2869, -0.1948,  0.2285],
        [-0.4989, -0.1988, -0.0816],
        [ 0.2976, -0.1694,  0.4376],
        [-0.3549,  0.4461, -0.4457],
        [ 0.0727,  0.0465,  0.3375]]), requires_grad=True)
b_pi = Variable(torch.zeros(1, d_pi), requires_grad=True)
# print("w_pi=", w_pi)
# print(len(w_pi),len(w_pi[0]))


w_sigmasq = Variable(torch.tensor([[ 0.4620,  0.1343, -0.0849],
        [-0.8474,  0.0259, -0.0375],
        [-0.3161,  0.0190,  0.0886],
        [-0.0915, -0.0600,  0.4042],
        [ 0.1791,  0.1515, -0.4525],
        [-0.0932,  0.4969,  0.0064],
        [ 0.1090, -0.1094,  0.0869],
        [-0.0806,  0.7299, -0.2096],
        [-0.1531, -0.6709,  0.2005],
        [ 0.5099, -0.4550, -0.4460],
        [ 0.3487,  0.1758, -0.1815],
        [ 0.2382, -0.0974,  0.5110],
        [-0.4196, -0.2602,  0.0413],
        [ 0.0359, -0.1504,  0.0266],
        [-0.3094, -0.1357, -0.0634],
        [ 0.6265,  0.2055,  0.3208],
        [ 0.1133, -0.0831, -0.1728],
        [-0.2422, -0.0281, -0.1813],
        [ 0.0922, -0.5186,  0.3124],
        [ 0.2322,  0.2743,  0.2735]]), requires_grad=True)
b_sigmasq = Variable(torch.zeros(1, d_sigmasq), requires_grad=True)
# print("w_sigmasq=",w_sigmasq)
# print(len(w_sigmasq),len(w_sigmasq[0]))

w_mu = Variable(torch.tensor([[-0.0888, -0.4100, -0.2018],
        [ 0.4153, -0.2675, -0.2625],
        [-0.2049, -0.6342, -0.3280],
        [ 0.2594, -0.1914,  0.0069],
        [ 0.5607,  0.0294, -0.1435],
        [ 0.3366, -0.0077, -0.2462],
        [-0.1864,  0.2326,  0.0487],
        [ 0.4836, -0.7427,  0.1813],
        [-0.0206,  0.1659,  0.1105],
        [ 0.4313,  0.8223,  0.1947],
        [ 0.2777,  0.5019,  0.4425],
        [ 0.6176, -0.1620,  0.1436],
        [ 0.3050,  0.0416,  0.5053],
        [-0.2599,  0.0488, -0.2147],
        [ 0.3073,  0.3612, -0.3028],
        [-0.1618, -0.3895, -0.0530],
        [ 0.2672,  0.3664,  0.4358],
        [-0.1633, -0.1025,  0.2994],
        [-0.5072,  0.0589,  0.1992],
        [ 0.0161, -0.1675,  0.3230]]), requires_grad=True)
b_mu = Variable(torch.zeros(1, d_mu), requires_grad=True)
# print("w_mu=", w_mu)
# print(len(w_mu),len(w_mu[0]))


## Prédiction

def predict(pi, mu):
    """ Fonction qui prédit la sortie en sélectionnant la composante dominante"""
    n, k = pi.shape
    _, kt = mu.shape
    t = int(kt / k)
    _, max_component = torch.max(pi, 1) #Indice de la gaussienne dominante (avec le plus grand coef de mélange)
    out = Variable(torch.zeros(n, t))
    for i in range(n):
        for j in range(t):
            out[i, j] = mu[i, max_component.data[i] * t + j] #On récupère la moyenne de la gaussienne dominante
    return out

## Propagation forward

def forward(x):
    """Fonction pour la propagation forward pour calculer les coefficients, moyennes et variances"""
    out = F.tanh(x.mm(w1) + b1)  #Activation couche cachée
    pi = F.softmax(out.mm(w_pi) + b_pi, dim=1)
    sigmasq = torch.exp(out.mm(w_sigmasq) + b_sigmasq)
    mu = out.mm(w_mu) + b_mu
    return pi, sigmasq, mu

## Definition PDF gaussienne

def gaussian_pdf(x, mu, sigmasq):
    """Fonction qui calcule la densité de probabilité gaussienne pour chaque composante"""
    return (1 / torch.sqrt(2 * np.pi * sigmasq)) * torch.exp((-1 / (2 * sigmasq)) * torch.norm((x - mu), 2, 1) ** 2)

## Definition de la fonction de cout

def loss_fn(pi, sigmasq, mu, target):
    """Fonction de perte"""
    losses = Variable(torch.zeros(n)) #initialisation pertes
    for i in range(k):
        likelihood_z_x = gaussian_pdf(target, mu[:, i * t : (i + 1) * t], sigmasq[:, i])
        losses += pi[:, i] * likelihood_z_x
    return -torch.sum(torch.log(losses))


## Entraînement  du reseau

# Optimiseur BFGS

# def train():
#     """Fonction d'entrainement du réseau"""
#     opt = optim.LBFGS([w1, b1, w_pi, b_pi, w_sigmasq, b_sigmasq, w_mu, b_mu], lr=0.5) #initialisation de l'optimiseur
#     x = Variable(torch.from_numpy(x_train_inv))
#     y = Variable(torch.from_numpy(y_train_inv))
#     epochs = 1000
#     for epoch in range(epochs):
#         def closure():
#             opt.zero_grad()
#             pi, sigmasq, mu = forward(x)
#             loss = loss_fn(pi, sigmasq, mu, y)
#             if epoch % 100 == 0:
#                 print("Epoch: {0}/{1}, Loss: {2}".format(epoch, epochs, loss.item()))
#                 if math.isinf(loss.item()):
#                     print(pi, sigmasq, mu)
#                 loss.backward() #backward calcule  les gradients des tenseurs par rapport à la fonction de perte
#             return loss
#         loss = opt.step(closure) #maj des poids

# Optimiseur Adam

def train():
    opt = optim.Adam([w1, b1, w_pi, b_pi, w_sigmasq, b_sigmasq, w_mu, b_mu], lr=0.01)
    x = Variable(torch.from_numpy(x_train_inv))
    y = Variable(torch.from_numpy(y_train_inv))
    epochs = 1000
    for epoch in range(epochs):
        opt.zero_grad()
        pi, sigmasq, mu = forward(x)
        loss = loss_fn(pi, sigmasq, mu, y)
        if epoch % 100 == 0:
            print("Epoch: {0}/{1}, Loss: {2}".format(epoch, epochs, loss.item()))
        loss.backward()
        opt.step()
    # return opt


## Programme principal

def main():

    #Entrainement
    train()

    #Prediction
    pi, sigmasq, mu = forward(Variable(torch.from_numpy(x_test)))
    preds = predict(pi, mu)

    #Isocontours
    x_grid, y_grid = np.meshgrid(np.linspace(-0.1, 1.1, 100), np.linspace(-0.1, 1.1, 100)) #Création de la grille
    density = torch.zeros(len(x_grid),len(y_grid))

    for i in range(len(x_grid)):
        for j in range(len(y_grid)):
            #Point parcouru de la grille
            x_point = torch.tensor([[x_grid[i, j]]], dtype=torch.float32)
            y_point = torch.tensor([[y_grid[i, j]]], dtype=torch.float32)

            pi_grid, sigmasq_grid, mu_grid = forward(x_point) #Calcul coef, moyenne et variance au point donné

            #Calcul de la densité de la probabilité au point donné
            prob_density = 0
            for m in range(k):  # k = nb de gaussiennes
                prob_density += (pi_grid[0, m]*(1/torch.sqrt(2*np.pi*sigmasq_grid[0, m]))*torch.exp(-0.5*((y_point-mu_grid[0, m*t:(m + 1)*t])**2)/sigmasq_grid[0, m]))
            density[i, j] = prob_density
    density = density.detach().numpy()

    #Tracé MDN
    plt.plot(x_train_inv, y_train_inv, "bo", alpha=0.5, markerfacecolor="none",label="Données")
    plt.plot(x_test, preds.data.numpy(), "r.", label="Prédictions")
    plt.contourf(x_grid, y_grid, np.log(1+density), levels=10, cmap="coolwarm")
    plt.colorbar();
    title = "Mixture Density Network ($N={0}$)".format(n)
    plt.title(title)
    plt.legend()
    plt.show()

    #Tracé coefficients de mélange
    plt.figure(figsize=(7, 7))
    for i in range(pi.shape[1]):
        plt.scatter(x_test, pi[:, i].detach().numpy())
    title = "Coefficients de mélange ($K={0}$)".format(k)
    plt.title(title)

    #Tracé Moyennes
    plt.figure(figsize=(7, 7))
    for i in range(mu.shape[1]):
        plt.scatter(x_test, mu[:, i].detach().numpy())
    title = "Moyennes de la MDN ($K={0}$)".format(k)
    plt.title(title)

    #Tracé Variances
    plt.figure(figsize=(7, 7))
    for i in range(sigmasq.shape[1]):
        plt.scatter(x_test, sigmasq[:, i].detach().numpy())
    title = "Variances de la MDN ($K={0}$)".format(k)
    plt.title(title)


if __name__ == "__main__":
    main()
    if len(sys.argv) == 2 and sys.argv[1] == "NotShow":
        print("It shows nothing")
    else:
        plt.show()



