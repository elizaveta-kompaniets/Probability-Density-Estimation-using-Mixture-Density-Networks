##CODE PYTHON POUR LA RESOLUTION D'UN PROBLEME DIRECT ET INVERSE EN 1D EN UTILISANT UN PERCEPTRON


## Modules

import torch
import torch.nn as nn #outils nécessaires pour construire et entraîner des RdN
import torch.optim as optim #algorithmes d'optimisation
import math
import numpy as np
import matplotlib.pyplot as plt


## Définition des données d'entrée

n = 1000  #nombre de points
t = torch.linspace(0, 1, n).unsqueeze(1) # t redimensionné en (n, 1)
epsilon = torch.rand(n, 1) * 0.2 - 0.1  #bruit uniforme
x = t + 0.3 * torch.sin(2 * math.pi * t) + epsilon



##############################################   Problème direct   ##############################################


## Paramètres pour le perceptron

input_size = 1
hidden_sizes = 5
output_size = 1

## Création du perceptron

perceptron = nn.Sequential(nn.Linear(input_size, hidden_sizes),nn.Tanh(),
                      nn.Linear(hidden_sizes, output_size), nn.Tanh())

# print(perceptron)


## Définition de la fonction de perte et de l'optimiseur

criterion = nn.MSELoss()
optimizer = optim.LBFGS(perceptron.parameters(), lr=0.1)  #optimiseur BFGS


## Entraînement du réseau

epochs = 1000

def closure():
    optimizer.zero_grad()  #initialisation des gradients
    outputs = perceptron(t)  #passage avant
    perte = criterion(outputs, x)  #calcul de la perte
    perte.backward()  #rétropropagation
    return perte

for epoch in range(epochs):
    optimizer.step(closure)

## Visualisation des résultats

with torch.no_grad():
    x_pred = perceptron(t)  # Prédictions du réseau

#Visualisation
plt.figure()
plt.scatter(t.numpy(), x.numpy(), label='Données d\'entrée', alpha=0.5, color='blue')
plt.scatter(t.numpy(), x_pred.numpy(), label='Données prédites par le perceptron',alpha=0.5, color='red')
plt.xlabel('theta')
plt.ylabel('x')
plt.title('Visualisation des données d\'entrée et des données prédites par le perceptron')
plt.legend()
plt.show()



##############################################   Problème inverse   ##############################################





## Paramètres pour le perceptron

input_size = 1
hidden_sizes = 20
output_size = 1

## Création du perceptron

perceptron_inverse = nn.Sequential(nn.Linear(input_size, hidden_sizes),nn.Tanh(),
                      nn.Linear(hidden_sizes, output_size), nn.Tanh())

# print(perceptron)


## Définition de la fonction de perte et de l'optimiseur

criterion = nn.MSELoss()  #perte des moindres carrés
# optimizer = optim.SGD(perceptron_inverse.parameters(), lr=0.01)  #stochastic gradient descent
optimizer = optim.LBFGS(perceptron_inverse.parameters(), lr=0.1)  #optimiseur BFGS

## Entraînement du réseau inverse
epochs = 1000

def closure_inverse():
    optimizer.zero_grad()  #initialisation des gradients
    outputs = perceptron_inverse(x)  #passage avant
    perte = criterion(outputs, t)  #calcul de la perte
    perte.backward()  #rétropropagation
    return perte

for epoch in range(epochs):
    optimizer.step(closure_inverse)

## Visualisation des résultats pour le problème inverse

#Prédictions du réseau inverse
with torch.no_grad():
    t_pred = perceptron_inverse(x)

# Visualisation des données originales et des prédictions inverses
plt.figure()
plt.scatter(x.numpy(), t.numpy(), label='Données d\'entrée', alpha=0.5, color='blue')
plt.scatter(x.numpy(), t_pred.numpy(), label='Données prédites par le perceptron', alpha=0.5, color='red')
plt.xlabel('x')
plt.ylabel('theta')
plt.title('Visualisation des données d\'entrée et des données prédites par le perceptron')
plt.legend()
plt.show()











