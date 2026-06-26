# This is following a tutorial not building from scratch
# Tutorial followed: https://i-systems.github.io/tutorial/KSNVE/220525/01_PINN.html

# The goal is to learn how to use PyTorch, DeepXDE, and backwards propagation
# implementation in order to improve my PINN from last week
# This is going to be for the equation f(x)=−x instead of the one on the tutorial

# I am going to implement the tutorial and attempt to comment line by line what is
# actually happening, so this is going to be more comment heavy than usual

import numpy as np
import matplotlib.pyplot as plt
import random
import math

minplot = -10
maxplot = 10
numplot = 200

# This is making 100 collocation points evenly spaced out between -1 and 1
# and putting it in an array called x
x = np.linspace(-10, 10, 100)
# Making an array called y that is just the negation of x
y = -x

# importing PyTorch I think
import torch

# tensor is basically a PyTorch array
x_train = torch.tensor(
    # reshape x so that instead of being 100 columns 1 row
    # its 100 rows and one column (so it looks like a vector for pytorch)
    # (samples * features)
    x.reshape(-1,1),
    dtype=torch.float32
)

# does the same thing it did to x to y
y_train = torch.tensor(
    y.reshape(-1,1),
    dtype=torch.float32
)

# creates the neural network
# sequential is just setting it up for us
model = torch.nn.Sequential(
    torch.nn.Linear(1,20),
    torch.nn.Tanh(),
    torch.nn.Linear(20,20),
    torch.nn.Tanh(),
    torch.nn.Linear(20,1)
)

def evaluate(x):
    # puts x in a tensor (pytorch array)
    x_tensor = torch.tensor([[x]], dtype=torch.float32)
    # does forwards propagation for you
    u = model(x_tensor)
    return u.item()

def plot():
    plot_x = [random.uniform(minplot, maxplot) for i in range(numplot)]
    plot_x.sort()
    plot_y = []
    for i in range(len(plot_x)):
        plot_y.append(evaluate(plot_x[i]))
            
    plt.plot(plot_x, plot_y, label = "PINN Plot")

    analytic_y = []

    for i in range(len(plot_x)):
        analytic_y.append(-plot_x[i])

    plt.plot(plot_x, analytic_y, label = "Analytical Plot")

    plt.show()

plot()

# is measuring the loss with mean squared error
loss_fn = torch.nn.MSELoss()

# PyTorch automatically gives us the evaluation
# of the neural network
prediction = model(x_train)

# computes (1/N)summ((y_hat - y) ^2)
# computes the loss at a specific point
loss = loss_fn(
    prediction,
    y_train
)

# uses Adam optimization (what is this? I will have to research later)
# updates all the weights in the model
optimizer = torch.optim.Adam(
    model.parameters(),
    # this is the learning rate
    lr=0.001
)

# automatically computes backwards propagation (that's crazy!)
# every parameter now has a .grad() for its respective gradient
loss.backward()

# move the weights
optimizer.step()

for epoch in range(5000):
    # resets all the gradients before calculating new ones
    optimizer.zero_grad()

    prediction = model(x_train)

    # calculates the total loss for all the collocation points
    loss = loss_fn(
        prediction,
        y_train
    )

    # Does the full backwards propagation all 5000 times
    loss.backward()

    # updates the weights each time
    optimizer.step()

    # every 500 iterations print out the loss each time for verification
    if epoch % 500 == 0:
        print(epoch, loss.item())

plot()
