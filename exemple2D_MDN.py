##CODE PYTHON POUR LA RESOLUTION D'UN PROBLEME INVERSE EN 2D EN UTILISANT UN MDN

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
d = 2 #dim entrée (theta 1 et theta 2)
t = 2 #dim sortie

# Probleme direct
L1=0.8
L2=0.2
theta1 = np.random.uniform(0.3, 1.2, (n, 1)).astype(np.float32)
theta2 = np.random.uniform(np.pi/2, 3*(np.pi/2), (n, 1)).astype(np.float32)

def equations(L1,L2,theta_1,theta_2):
    """Fonction qui calcule les coordonées du bras du robot"""
    x1 = L1*np.cos(theta_1)-L2*np.cos(theta_1+theta_2)
    x2 = L1*np.sin(theta_1)-L2*np.sin(theta_1+theta_2)
    return x1,x2

x1,x2=equations(L1,L2,theta1,theta2)
x_train=np.hstack((theta1, theta2)) #Concaténation des données d'entrée
y_train=np.hstack((x1, x2)) #Concaténation des données de sortie

# Probleme inverse
x_train_inv = y_train
y_train_inv = x_train

# Données test
x_test = np.array([[L1-L2,0]]).astype(np.float32) #point de coordonnées (x1,x2) de test
# x_test = np.array([[0,L1+L2]]).astype(np.float32) #point de coordonnées (x1,x2) de test
# x_test = np.array([[L2,L1]]).astype(np.float32) #point de coordonnées (x1,x2) de test

# Dimensions
h = 30  #dimension couche cachée
k = 5  #nombre de gaussiennes
d_pi = k
d_sigmasq = k
d_mu = t * k

## Initialisation des paramètres (poids aléatoires)

w1 = Variable(torch.rand(d, h) * np.sqrt(2 / (d + h)), requires_grad=True) #poids couche cachée, requires_grad=True pour pouvoir calculer les gradients avec backward() et maj des poids
# print("w1=", w1)
# print(len(w1),len(w1[0]))

b1 = Variable(torch.zeros(1, h), requires_grad=True) #bias couche cachée

w_pi = Variable(torch.randn(h, d_pi) * np.sqrt(2 / (d + h)), requires_grad=True)
b_pi = Variable(torch.zeros(1, d_pi), requires_grad=True)
# print("w_pi=", w_pi)
# print(len(w_pi),len(w_pi[0]))

w_sigmasq = Variable(torch.randn(h, d_sigmasq) * np.sqrt(2 / (d + h)), requires_grad=True)
b_sigmasq = Variable(torch.zeros(1, d_sigmasq), requires_grad=True)
# print("w_sigmasq=",w_sigmasq)
# print(len(w_sigmasq),len(w_sigmasq[0]))

w_mu = Variable(torch.randn(h, d_mu) * np.sqrt(2 / (d + h)), requires_grad=True)
b_mu = Variable(torch.zeros(1, d_mu), requires_grad=True)
# print("w_mu=", w_mu)
# print(len(w_mu),len(w_mu[0]))



## Prédiction

def predict(pi, mu):
    """ Fonction qui prédit la sortie en sélectionnant la composante dominante"""
    n, k = pi.shape
    _, kt = mu.shape
    t = int(kt / k)
    _, max_component = torch.max(pi, 1) #Indice de la composante dominante (avec le plus grand coef de mélange)
    out = Variable(torch.zeros(n, t))
    for i in range(n):
        for j in range(t):
            out[i, j] = mu[i, max_component.data[i] * t + j] #On récupère la moyenne de la composante dominante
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
#     opt = optim.LBFGS([w1, b1, w_pi, b_pi, w_sigmasq, b_sigmasq, w_mu, b_mu], lr=0.1) #initialisation de l'optimiseur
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
    opt = optim.Adam([w1, b1, w_pi, b_pi, w_sigmasq, b_sigmasq, w_mu, b_mu], lr=0.001)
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


## Programme principal

def main():

    #Entrainement
    train()

    #Prediction
    pi, sigmasq, mu = forward(Variable(torch.from_numpy(x_test)))
    preds = predict(pi, mu)

    print('(x1,x2)=',preds)

    #Isocontours

    x_grid, y_grid = np.meshgrid(np.linspace(-0.1, 1.1, 100), np.linspace(-0.1, 1.1, 100)) #Création de la grille
    density = torch.zeros(len(x_grid),len(y_grid))

    for i in range(len(x_grid)):
        for j in range(len(y_grid)):
            #Point parcouru de la grille
            x_point = torch.tensor([[x_grid[i, j]]], dtype=torch.float32)
            y_point = torch.tensor([[y_grid[i, j]]], dtype=torch.float32)
            point=np.hstack([x_point,y_point])

            pi_grid, sigmasq_grid, mu_grid = forward(Variable(torch.from_numpy(point))) #Calcul coef, moyenne et variance au point donné

            #Calcul de la densité de probabilité au point donné
            prob_density = 0
            for m in range(k):  # k = nb de gaussiennes
                mu_m = mu_grid[:, m]
                sigma_m = torch.sqrt(sigmasq_grid[:, m])
                prob_density += pi_grid[0, m] * gaussian_pdf(Variable(torch.from_numpy(point)),mu_m,sigma_m)
            density[i, j] = prob_density

    density = density.detach().numpy()


    #Tracé point de test + point estimé

    test=x_test.tolist()[0] #Conversion des coordonnées pour le tracé
    estim=equations(L1,L2,preds.tolist()[0][0],preds.tolist()[0][1]) #Récuperatiton des coordonnées du point estimé

    plt.plot(test[0], test[1], "bo", alpha=0.5,label="Point test")
    plt.plot(estim[0],estim[1], "ro", alpha=0.5, label="Point estimé")
    plt.contourf(x_grid, y_grid, np.log(1+density), levels=10, cmap="coolwarm")
    plt.colorbar();
    plt.xlim(-0.1,1.1)
    plt.ylim(-0.1,1.1)
    plt.grid()
    plt.xlabel('Abscisse x1')
    plt.ylabel('Ordonnée x2')
    title = "Mixture density network ($N={0}$)".format(n)
    plt.title(title)
    plt.legend()
    plt.show()


##
if __name__ == "__main__":
    main()
    if len(sys.argv) == 2 and sys.argv[1] == "NotShow":
        print("It shows nothing")
    else:
        plt.show()

