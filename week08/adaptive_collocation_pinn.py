import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import math

# Eigenvalue PINN

eig_x = np.linspace(0, 1, 100)
eig_lr = 0.001
eig_npl = 20

eigenvalue_pinn_model = torch.nn.Sequential(
    torch.nn.Linear(1,eig_npl),
    torch.nn.Tanh(),

    torch.nn.Linear(eig_npl,eig_npl),
    torch.nn.Tanh(),

    torch.nn.Linear(eig_npl,1)
)

E = torch.nn.Parameter(torch.tensor(random.uniform(1,15), dtype=torch.float32))
eig_optim = torch.optim.Adam(list(eigenvalue_pinn_model.parameters()) + [E], lr = eig_lr)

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
                print("What batch size do you want?")
                batch_size = int(input("> "))
                # print("How many total collocation points do you want generated?")
                # numcoll = int(input("> "))
                print("What is the range of points you would like generated?")
                mincoll = float(input("Input min: "))
                maxcoll = float(input("Input max: "))
                collocation_x = [random.uniform(mincoll, maxcoll) for i in range(batch_size)]
                loss_check = [random.uniform(mincoll, maxcoll) for i in range(10000)]
                loss_check = torch.tensor(loss_check,dtype=torch.float32, requires_grad=True).reshape(-1,1)
            else:
                collocation_x = input("Input Collocation Points: ").split()
                collocation_x = [float(x) for x in collocation_x]
                
            collocation_x = torch.tensor(collocation_x, dtype=torch.float32, requires_grad=True).reshape(-1,1)

            print("How many times would you like the gradient to get run?")
            epoch = int(input("> "))

            if randcoll.lower() == "random":
                ploss = loss(loss_check)
            else:
                ploss = loss(collocation_x)
            
            print(f"Initial Loss: {ploss.item()}")

            for i in range(0,epoch):
                if randcoll.lower() == "random":
                    if i < 1000:
                        collocation_x = [random.uniform(mincoll, maxcoll) for i in range(batch_size)]
                        collocation_x = torch.tensor(collocation_x, dtype=torch.float32, requires_grad=True).reshape(-1,1)
                    elif i % 200 == 0:
                        adaptive_size = int(batch_size * 0.6)
                        random_size = batch_size - adaptive_size

                        candidate_x = torch.rand(batch_size * 10, 1)
                        candidate_x = candidate_x * (maxcoll - mincoll) + mincoll
                        candidate_x.requires_grad_(True)
                        residuals = residual_sqr(candidate_x).detach().squeeze()
                        _, indices = torch.topk(residuals, adaptive_size)

                        adaptive_points = candidate_x[indices]
                        adaptive_points = adaptive_points.detach().clone()

                        random_points = torch.rand(random_size, 1)
                        random_points = random_points * (maxcoll - mincoll) + mincoll

                        collocation_x = torch.cat((adaptive_points, random_points), dim=0)

                        permutation = torch.randperm(batch_size)
                        collocation_x = collocation_x[permutation]

                        collocation_x.requires_grad_(True)

                current_loss = update(collocation_x)

                if i % 500 == 0:
                    # print(f"Epoch {i}: {current_loss}")
                    if randcoll.lower() == "random":
                        ploss_check = loss(loss_check)
                        print(f"Epoch {i}: Loss = {ploss_check}, E = {E.item()}")
                    else:
                        print(f"Epoch {i}: Loss = {current_loss}, E = {E.item()}")

            if randcoll.lower() == "random":
                ploss2 = loss(loss_check)
            else:
                ploss2 = loss(collocation_x)

            print(f"Initial Loss: {ploss.item()}")
            print(f"Final Loss: {ploss2.item()}")

            global learned_energy
            global learned_wave
            global learned_x
            
            learned_energy = E.item()
            learned_x = torch.linspace(0,1,200).reshape(-1,1)
            learned_wave = eigenvalue_pinn_model(learned_x).detach()
            print(f"New E: {learned_energy}")
            # print(f"New WavInit = {learned_wave}")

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
                analytic_y.append(math.sqrt(2) * math.sin(math.pi * plot_x[i]))

            plt.plot(plot_x, analytic_y, label = "Analytical Plot")

            plt.show()
        
        else:
            print(f"{inp} is not a valid command\n" \
                   "Please enter a valid command or 'Help' to see all supported commands\n")
            
def evaluate(x):
    # puts x in a tensor (pytorch array)
    x_tensor = torch.tensor([[x]], dtype=torch.float32)
    # does forwards propagation for you
    u = eigenvalue_pinn_model(x_tensor)
    print(f"\nOutput: {u.item()}\n")
    return u.item()

def residual_sqr(x):
    psi = eigenvalue_pinn_model(x)
    psi_x = torch.autograd.grad(psi, x, grad_outputs=torch.ones_like(psi), create_graph=True)[0]
    psi_xx = torch.autograd.grad(psi_x, x, grad_outputs=torch.ones_like(psi_x), create_graph=True)[0]
    residual = psi_xx + E*psi
    return residual**2

def loss(collocation_x):
    physics_loss = torch.mean(residual_sqr(collocation_x))
    left = torch.tensor([[0.0]], dtype=torch.float32)
    right = torch.tensor([[1.0]], dtype=torch.float32)
    psi_left = eigenvalue_pinn_model(left)
    psi_right = eigenvalue_pinn_model(right)
    psi = eigenvalue_pinn_model(collocation_x)

    norm = torch.mean(psi**2)
    norm_loss = (norm-1)**2

    bc_loss = torch.mean(psi_left**2 + psi_right**2)

    return physics_loss + bc_loss + norm_loss
    
def update(collocation_x):
    eig_optim.zero_grad()
    loss_tensor = loss(collocation_x)
    loss_tensor.backward()
    eig_optim.step()
    return loss_tensor.item()

main()