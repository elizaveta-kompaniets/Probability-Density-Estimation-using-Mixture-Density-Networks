# Probability Density Estimation using Mixture Density Networks


This final-year engineering project conducted at the École Nationale Supérieure d'Électricité et de Mécanique (Université de Lorraine) focuses on estimating probability density functions using neural networks to solve inverse problems. The work explores how Mixture Density Networks (MDN), introduced by Bishop in 1994, can overcome the limitations of traditional neural networks when dealing with multimodal probability distributions.

The implementation was carried out in Python using the PyTorch framework. The MDN approach was first tested on simple one-dimensional inverse problems to understand its ability to model complex conditional distributions, and then extended to a more advanced application — the inverse kinematics of a two-link robotic arm.

The project compares the performance of classical feedforward neural networks and MDNs trained with different optimization algorithms. The MDNs successfully estimated multimodal conditional probability distributions P(θ∣x), providing more accurate and interpretable results than standard networks.

Experimental results demonstrated that MDNs capture multiple valid solutions for the same input, yielding a richer representation of uncertainty in inverse problems. The models trained with the Adam optimizer achieved stable convergence and accurate density estimation.

This project highlights the potential of Mixture Density Networks as a powerful tool for solving complex inverse problems in engineering, robotics, and physical modeling, where traditional point-estimation methods fail to represent the full probability landscape.
