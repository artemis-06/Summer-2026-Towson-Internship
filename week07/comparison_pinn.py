import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import math

# MAIN

def main():
    running = True

    while running:

        print("\nMain Menu")
        print("1: Batch PINN")
        print("2: Non-Batch PINN")
        print("3: Compare Train")
        print("4: Exit")

        choice = input("> ")

        if choice == "1":
            batch_main()

        elif choice == "2":
            non_batch_main()

        elif choice == "3":


            batch_epoch_losses = []
            non_batch_epoch_losses = []


            print("BATCH PINN TRAINING OPTIONS")
            print("Would you like to generate random collocation points or input them manually?")
            randcoll = input("> ")
            collocation_x = []
            if randcoll.lower() == "random":
                print("What batch size do you want?")
                batch_size = int(input("> "))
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
                ploss = batch_loss(loss_check)
            else:
                ploss = batch_loss(collocation_x)
                        
            print(f"Initial Loss: {ploss.item()}")

            for i in range(0,epoch):
                if randcoll.lower() == "random":
                    collocation_x = [random.uniform(mincoll, maxcoll) for i in range(batch_size)]
                    collocation_x = torch.tensor(collocation_x, dtype=torch.float32, requires_grad=True).reshape(-1,1)
            
                current_loss = batch_update(collocation_x)
            
                if i % 500 == 0:
                                
                    if randcoll.lower() == "random":
                        ploss_check = batch_loss(loss_check)
                        #print(f"Epoch {i}: Loss = {ploss_check}, E = {batch_E.item()}")
                        batch_epoch_losses.append({
                            "epoch": i,
                            "train_loss": current_loss,
                            "validation_loss": ploss_check.item(),
                            "E": batch_E.item()
                        })                    
                    else:
                        #print(f"Epoch {i}: Loss = {current_loss}, E = {batch_E.item()}")
                        batch_epoch_losses.append({
                            "epoch": i,
                            "train_loss": current_loss,
                            "validation_loss": current_loss,
                            "E": batch_E.item()
                        })
            
            if randcoll.lower() == "random":
                ploss2 = batch_loss(loss_check)
            else:
                ploss2 = batch_loss(collocation_x)

            print("BATCH LOSS")
            print(f"Initial Loss: {ploss.item()}")
            print(f"Final Loss: {ploss2.item()}")
            print("\n")
            print("\n")
            
            # NON-BATCH PINN
            print("NON-BATCH PINN TRAINING OPTIONS")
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
            #print(f"Initial Loss: {ploss.item()}")
            non_batch_epoch_losses.append({
                "epoch": 0,
                "train_loss": ploss.item(),
                "validation_loss": ploss.item(),
                "E": E.item()
            })
            
            for i in range(0,epoch):
                current_loss = update(collocation_x)
                if i % 500 == 0:
                    ploss_check = loss(loss_check)
                    # print(f"Epoch {i}: {current_loss}")
                    #print(f"Epoch {i}: Loss = {current_loss}, E = {E.item()}")
                    non_batch_epoch_losses.append({
                        "epoch": i,
                        "train_loss": current_loss,
                        "validation_loss": ploss_check.item(),
                        "E": E.item()
                    })
            
            ploss2 = loss(collocation_x)
            print(f"Initial Loss: {ploss.item()}")
            print(f"Loss After One Pass: {ploss2.item()}")
            
            # GENERATED PRINTING

            print("\n")
            #print("=" * 90)
            #print("                    PINN TRAINING COMPARISON")
            #print("=" * 90)

            print(f"{'Epoch':<8}"
                f"{'Batch Loss':<15}"
                f"{'Non-Batch Loss':<15}"
                f"{'Batch E':<15}"
                f"{'Non-Batch E':<15}")

            #print("-" * 90)

            for batch, nonbatch in zip(batch_epoch_losses, non_batch_epoch_losses):

                print(f"{batch['epoch']:<8}"
                    f"{batch['validation_loss']:<15.6f}"
                    f"{nonbatch['validation_loss']:<15.6f}"
                    f"{batch['E']:<15.6f}"
                    f"{nonbatch['E']:<15.6f}")

            #print("=" * 90)

            # FINAL TABLE GENERATED PRINTING

            #print("\nFINAL RESULTS")
            #print("-" * 35)

            print(f"Batch PINN:")
            print(f"Final Validation Loss : {batch_epoch_losses[-1]['validation_loss']:.6f}")
            print(f"Learned Eigenvalue    : {batch_epoch_losses[-1]['E']:.6f}")

            print()

            print(f"Non-Batch PINN:")
            print(f"Final Validation Loss : {non_batch_epoch_losses[-1]['validation_loss']:.6f}")
            print(f"Learned Eigenvalue    : {non_batch_epoch_losses[-1]['E']:.6f}")

        elif choice == "4":
            running = False

        else:
            print("Invalid option")

# BATCH PINN

batch_x = np.linspace(0, 1, 100)
batch_lr = 0.001
batch_npl = 20

batch_pinn_model = torch.nn.Sequential(
    torch.nn.Linear(1,batch_npl),
    torch.nn.Tanh(),

    torch.nn.Linear(batch_npl,batch_npl),
    torch.nn.Tanh(),

    torch.nn.Linear(batch_npl,1)
)

batch_E = torch.nn.Parameter(torch.tensor(random.uniform(1,15), dtype=torch.float32))
batch_optim = torch.optim.Adam(list(batch_pinn_model.parameters()) + [batch_E], lr = batch_lr)

def batch_main():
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
                ploss = batch_loss(loss_check)
            else:
                ploss = batch_loss(collocation_x)
            
            print(f"Initial Loss: {ploss.item()}")

            for i in range(0,epoch):
                if randcoll.lower() == "random":
                    collocation_x = [random.uniform(mincoll, maxcoll) for i in range(batch_size)]
                    collocation_x = torch.tensor(collocation_x, dtype=torch.float32, requires_grad=True).reshape(-1,1)

                current_loss = batch_update(collocation_x)

                if i % 500 == 0:
                    # print(f"Epoch {i}: {current_loss}")
                    if randcoll.lower() == "random":
                        ploss_check = batch_loss(loss_check)
                        print(f"Epoch {i}: Loss = {ploss_check}, E = {batch_E.item()}")
                    else:
                        print(f"Epoch {i}: Loss = {current_loss}, E = {batch_E.item()}")

            if randcoll.lower() == "random":
                ploss2 = batch_loss(loss_check)
            else:
                ploss2 = batch_loss(collocation_x)

            print(f"Initial Loss: {ploss.item()}")
            print(f"Final Loss: {ploss2.item()}")

            global learned_energy
            global learned_wave
            global learned_x
            
            learned_energy = batch_E.item()
            learned_x = torch.linspace(0,1,200).reshape(-1,1)
            learned_wave = batch_pinn_model(learned_x).detach()
            print(f"New E: {learned_energy}")
            # print(f"New WavInit = {learned_wave}")

        elif inp.lower() == "evaluate":
            val = float(input("Input Value: "))
            batch_eval(val)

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
                plot_y.append(batch_eval(plot_x[i]))
            
            plt.plot(plot_x, plot_y, label = "PINN Plot")

            analytic_y = []

            for i in range(len(plot_x)):
                analytic_y.append(math.sqrt(2) * math.sin(math.pi * plot_x[i]))

            plt.plot(plot_x, analytic_y, label = "Analytical Plot")

            plt.show()
        
        else:
            print(f"{inp} is not a valid command\n" \
                   "Please enter a valid command or 'Help' to see all supported commands\n")
            
def batch_eval(x):
    # puts x in a tensor (pytorch array)
    x_tensor = torch.tensor([[x]], dtype=torch.float32)
    # does forwards propagation for you
    u = batch_pinn_model(x_tensor)
    print(f"\nOutput: {u.item()}\n")
    return u.item()

def batch_resid_sqr(x):
    psi = batch_pinn_model(x)
    psi_x = torch.autograd.grad(psi, x, grad_outputs=torch.ones_like(psi), create_graph=True)[0]
    psi_xx = torch.autograd.grad(psi_x, x, grad_outputs=torch.ones_like(psi_x), create_graph=True)[0]
    residual = psi_xx + batch_E*psi
    return residual**2

def batch_loss(collocation_x):
    physics_loss = torch.mean(batch_resid_sqr(collocation_x))
    left = torch.tensor([[0.0]], dtype=torch.float32)
    right = torch.tensor([[1.0]], dtype=torch.float32)
    psi_left = batch_pinn_model(left)
    psi_right = batch_pinn_model(right)
    psi = batch_pinn_model(collocation_x)

    norm = torch.mean(psi**2)
    norm_loss = (norm-1)**2

    bc_loss = torch.mean(psi_left**2 + psi_right**2)

    return physics_loss + bc_loss + norm_loss
    
def batch_update(collocation_x):
    batch_optim.zero_grad()
    loss_tensor = batch_loss(collocation_x)
    loss_tensor.backward()
    batch_optim.step()
    return loss_tensor.item()


# NON BATCH PINN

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

def non_batch_main():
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

            for i in range(0,epoch):
                current_loss = update(collocation_x)
                if i % 500 == 0:
                    # print(f"Epoch {i}: {current_loss}")
                    print(f"Epoch {i}: Loss = {current_loss}, E = {E.item()}")

            ploss2 = loss(collocation_x)
            print(f"Initial Loss: {ploss.item()}")
            print(f"Loss After One Pass: {ploss2.item()}")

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