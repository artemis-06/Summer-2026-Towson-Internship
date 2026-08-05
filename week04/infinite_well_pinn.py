import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import math

x = np.linspace(0, 1, 100)
learning_rate = 0.001
npl = 20

# sets up the structure of the pinn the same as the one implemented
# last week from scratch in order to maintain consistency (to properly compare results)
pytorch_pinn_model = torch.nn.Sequential(
    torch.nn.Linear(1,npl),
    torch.nn.Tanh(),

    torch.nn.Linear(npl,npl),
    torch.nn.Tanh(),

    torch.nn.Linear(npl,1)
)
   

optimizer = torch.optim.Adam(pytorch_pinn_model.parameters(), lr = learning_rate)


def main():
    running = True

    print("\nWelcome to PINN\n")
    print("Train: input training data to update PINN\n" \
          "Evaluate: input a value for the PINN to solve\n" \
          "Plot: show the current neural network curve compared to the analytic\n" \
          "Exit: exit the application\n" \
          "Help: view instructions\n")

    while running:
        
        inp = input("> ")

        if inp.lower() == "train":
            print("Would you like to generate random collocation points or input them manually?")
            randcoll = input("> ")
            collocation_x = []
            if randcoll.lower() == "random":
                print("How many collocation points do you want generated?")
                numcoll = int(input("> "))
                print("What is the range of points you would like generated?")
                mincoll = float(input("Input min: "))
                maxcoll = float(input("Input max: "))
                collocation_x = [random.uniform(mincoll, maxcoll) for i in range(numcoll)]
            else:
                collocation_x = input("Input Collocation Points: ").split()
                collocation_x = [float(x) for x in collocation_x]
                
            collocation_x = torch.tensor(collocation_x, dtype=torch.float32, requires_grad=True).reshape(-1,1)
            
            print("How many times would you like the gradient to get run?")
            epoch = int(input("> "))

            ploss = loss(collocation_x)
            print(f"Initial Loss: {ploss.item()}")

        # this is a hard coded initial condition... could probably be updated to have
        # a dynamic initial condition, but for the sake of simplicity not right now
            
        #     layers = [hidden_layer01, hidden_layer02, convergence_weights]
        #     bias_layers = [hidden_layer01_bias, hidden_layer02_bias, output_bias]

            for i in range(0,epoch):
                current_loss = gradient_update(collocation_x)
                if i % 500 == 0:
                    print(f"Epoch {i}: {current_loss}")

            ploss2 = loss(collocation_x)
            print(f"Initial Loss: {ploss.item()}")
            print(f"Loss After One Pass: {ploss2.item()}")

        elif inp.lower() == "evaluate":
            val = float(input("Input Value: "))
            evaluate(val)

        elif inp.lower() == "exit":
            print("Exiting Application\n")
            running = False

        elif inp.lower() == "help":
            print("Train: input training data to update PINN\n" \
                  "Evaluate: input a value for the PINN to solve\n" \
                  "Plot: show the current neural network curve compared to the analytic\n" \
                  "Exit: exit the application\n" \
                  "Help: view instructions\n")
        
        elif inp.lower() == "plot":
            print("Would you like the plot to be a set of randomly generated points or would " \
                  "you like to manually enter in the points you would like to see?")
            randplot = input("> ")
            if randplot.lower() == "random":
                print("How many plot points do you want generated?")
                numplot = int(input("> "))
                print("What is the range of points you would like generated?")
                minplot = float(input("Input min: "))
                maxplot = float(input("Input max: "))
                plot_x = [random.uniform(minplot, maxplot) for i in range(numplot)]
            else:
                plot_x = input("Input x-values: ").split()
                plot_x = [float(x) for x in plot_x]

            plot_x.sort()
            plot_y = []
            for i in range(len(plot_x)):
                plot_y.append(evaluate(plot_x[i]))
            
            plt.plot(plot_x, plot_y, label = "PINN Plot")

            analytic_y = []

            for i in range(len(plot_x)):
                analytic_y.append(math.sin(math.pi * plot_x[i]))

            plt.plot(plot_x, analytic_y, label = "Analytical Plot")

            plt.show()
        
        else:
            print(f"{inp} is not a valid command\n" \
                   "Please enter a valid command or 'Help' to see all supported commands\n")
            
def evaluate(x):
    # puts x in a tensor (pytorch array)
    x_tensor = torch.tensor([[x]], dtype=torch.float32)
    # does forwards propagation for you
    u = pytorch_pinn_model(x_tensor)
    print(f"\nOutput: {u.item()}\n")
    return u.item()

# COMMENT HERE GO UNDERSTAND

def residual_sqr(x):
    psi = pytorch_pinn_model(x)

    psi_x = torch.autograd.grad(psi, x, grad_outputs=torch.ones_like(psi), create_graph=True)[0]

    psi_xx = torch.autograd.grad(psi_x, x, grad_outputs=torch.ones_like(psi_x), create_graph=True)[0]

    residual = psi_xx + (math.pi**2)*psi

    return residual**2

def loss(collocation_x):
    physics_loss = torch.mean(residual_sqr(collocation_x))
    left = torch.tensor([[0.0]], dtype=torch.float32)
    right = torch.tensor([[1.0]], dtype=torch.float32)
    psi_left = pytorch_pinn_model(left)
    psi_right = pytorch_pinn_model(right)

    middle = torch.tensor([[0.5]], dtype=torch.float32)
    psi_middle = pytorch_pinn_model(middle)
    middle_loss = (psi_middle - 1)**2

    bc_loss = psi_left**2 + psi_right**2

    return physics_loss + bc_loss + middle_loss
    
def gradient_update(collocation_x):
    optimizer.zero_grad()
    loss_tensor = loss(collocation_x)
    loss_tensor.backward()
    optimizer.step()
    return loss_tensor.item()

main()