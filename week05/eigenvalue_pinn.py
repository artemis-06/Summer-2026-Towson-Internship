import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import math

# Shared Info (between pinns)
learned_wave = None
learned_energy = None
learned_x = None
initial_momentum = 1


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

# Time Dependent PINN

timedp_x = np.linspace(-1, 1, 100)
timedp_lr = 0.001
timedp_npl = 50

timedp_pinn_model = torch.nn.Sequential(
    torch.nn.Linear(2,timedp_npl),
    torch.nn.Tanh(),

    torch.nn.Linear(timedp_npl,timedp_npl),
    torch.nn.Tanh(),

    torch.nn.Linear(timedp_npl,2)
)

timedp_optim = torch.optim.Adam(timedp_pinn_model.parameters(), lr = timedp_lr)

def main():
    running = True

    while running:

        print("\nMain Menu")
        print("1: Eigenvalue PINN")
        print("2: Time Dependent PINN")
        print("3: Exit")

        choice = input("> ")

        if choice == "1":
            eig_pinn_func()

        elif choice == "2":
            if learned_wave is None:
                print("Please train eigenvalue PINN first.")
            else:
                timedp_pinn_func()

        elif choice == "3":
            running = False

        else:
            print("Invalid option")

def eig_pinn_func():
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

            ploss = eig_loss(collocation_x)
            print(f"Initial Loss: {ploss.item()}")

            for i in range(0,epoch):
                current_loss = eig_grad_update(collocation_x)
                if i % 500 == 0:
                    # print(f"Epoch {i}: {current_loss}")
                    print(f"Epoch {i}: Loss = {current_loss}, E = {E.item()}")

            ploss2 = eig_loss(collocation_x)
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
            eig_evaluate(val)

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
                plot_y.append(eig_evaluate(plot_x[i]))
            
            plt.plot(plot_x, plot_y, label = "PINN Plot")

            analytic_y = []

            for i in range(len(plot_x)):
                analytic_y.append(math.sqrt(2) * math.sin(math.pi * plot_x[i]))

            plt.plot(plot_x, analytic_y, label = "Analytical Plot")

            plt.show()
        
        else:
            print(f"{inp} is not a valid command\n" \
                   "Please enter a valid command or 'Help' to see all supported commands\n")
            
def eig_evaluate(x):
    # puts x in a tensor (pytorch array)
    x_tensor = torch.tensor([[x]], dtype=torch.float32)
    # does forwards propagation for you
    u = eigenvalue_pinn_model(x_tensor)
    print(f"\nOutput: {u.item()}\n")
    return u.item()

def eig_residual_sqr(x):
    psi = eigenvalue_pinn_model(x)

    psi_x = torch.autograd.grad(psi, x, grad_outputs=torch.ones_like(psi), create_graph=True)[0]

    psi_xx = torch.autograd.grad(psi_x, x, grad_outputs=torch.ones_like(psi_x), create_graph=True)[0]

    residual = psi_xx + E*psi

    return residual**2

def eig_loss(collocation_x):
    physics_loss = torch.mean(eig_residual_sqr(collocation_x))
    left = torch.tensor([[0.0]], dtype=torch.float32)
    right = torch.tensor([[1.0]], dtype=torch.float32)
    psi_left = eigenvalue_pinn_model(left)
    psi_right = eigenvalue_pinn_model(right)
    psi = eigenvalue_pinn_model(collocation_x)

    norm = torch.mean(psi**2)
    norm_loss = (norm-1)**2

    bc_loss = torch.mean(psi_left**2 + psi_right**2)

    return physics_loss + bc_loss + norm_loss
    
def eig_grad_update(collocation_x):
    eig_optim.zero_grad()
    loss_tensor = eig_loss(collocation_x)
    loss_tensor.backward()
    eig_optim.step()
    return loss_tensor.item()

def timedp_pinn_func():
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
            collocation_t = []
            if randcoll.lower() == "random":
                print("How many collocation points do you want generated?")
                numcoll = int(input("> "))
                print("What is the range of position points (x) you would like generated?")
                mincoll = float(input("Input min: "))
                maxcoll = float(input("Input max: "))
                collocation_x = [random.uniform(mincoll, maxcoll) for i in range(numcoll)]
                print("What is the range of time points (t) you would like generated?")
                mincoll = float(input("Input min: "))
                maxcoll = float(input("Input max: "))
                collocation_t = [random.uniform(mincoll, maxcoll) for i in range(numcoll)]
            else:
                collocation_x = input("Input Position Collocation Points: ").split()
                collocation_x = [float(x) for x in collocation_x]
                collocation_t = input("Input Time Collocation Points: ").split()
                collocation_t = [float(t) for t in collocation_t]
            
            full_collocation = []
            for i in range(0, len(collocation_x)):
                full_collocation.append((collocation_x[i], collocation_t[i]))
            
            full_collocation = torch.tensor(full_collocation, dtype=torch.float32, requires_grad=True)
            
            print("How many times would you like the gradient to get run?")
            epoch = int(input("> "))

            global initial_momentum
            print("What would you like the initial momentum to be?")
            initial_momentum = float(input(">"))

            ploss = loss(full_collocation)
            print(f"Initial Loss: {ploss.item()}")

            for i in range(0,epoch):
                current_loss = gradient_update(full_collocation)
                if i % 500 == 0:
                    print(f"Epoch {i}: {current_loss}")

            ploss2 = loss(full_collocation)
            print(f"Initial Loss: {ploss.item()}")
            print(f"Loss After One Pass: {ploss2.item()}")

        elif inp.lower() == "evaluate":
            x_val = float(input("Input Position (x) Value: "))
            t_val = float(input("Input Time (t) Value: "))
            full_input = (x_val, t_val)
            evaluate(full_input)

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
            
            fixed = ""
            fixed_pos = 0
            fixed_time = 0

            print("Would you like time or position fixed?")
            fixed = input("> ")

            if randplot.lower() == "random":
                print("How many plot points do you want generated?")
                numplot = int(input("> "))
                if fixed.lower() == "position":
                    print("What would you like the fixed position (x-value) to be?")
                    fixed_pos = float(input("> "))
                    print("What is the range of time (t) points you would like generated?")
                    minplot = float(input("Input min: "))
                    maxplot = float(input("Input max: "))
                    plot_t = [random.uniform(minplot, maxplot) for i in range(numplot)]
                else:
                    print("What would you like the fixed time (t-value) to be?")
                    fixed_time = float(input("> "))
                    print("What is the range of position (x) points you would like generated?")
                    minplot = float(input("Input min: "))
                    maxplot = float(input("Input max: "))
                    plot_x = [random.uniform(minplot, maxplot) for i in range(numplot)]
            else:
                if fixed.lower() == "position":
                    fixed_pos = input("Fixed Position: ")
                    plot_t = input("Input t-value(s): ").split()
                    plot_t = [float(t) for t in plot_t]
                else:
                    fixed_time = float(input("Fixed Time: "))
                    plot_x = input("Input x-value(s): ").split()
                    plot_x = [float(x) for x in plot_x]

            full_plot_inp = []

            if fixed.lower() == "position":
                for i in range(0, len(plot_t)):
                    full_plot_inp.append((fixed_pos, plot_t[i]))
            else:
                for i in range(0, len(plot_x)):
                    full_plot_inp.append((plot_x[i], fixed_time))

            full_plot_inp.sort()
            plot_u = []
            plot_v = []
            plot_full = []
            
            for i in range(len(full_plot_inp)):
                output = evaluate(full_plot_inp[i])
                match (output):
                    case (u, v):
                        uitem = u.item()
                        vitem = v.item()
                        plot_u.append(uitem)
                        plot_v.append(vitem)
                        plot_full.append(uitem**2 + vitem**2)

            if fixed.lower() == "position":
                plot_t.sort()
            else:
                plot_x.sort()
            
            
            if fixed.lower() == "position":
                plt.plot(plot_t, plot_u, color="blue", label="Real Part (u)")
                plt.plot(plot_t, plot_v, color="orange", label="Imaginary Part (v)")
                plt.plot(plot_t, plot_full, color="green", label="Probability Density |ψ|²")
            else:
                plt.plot(plot_x, plot_u, color="blue", label="Real Part (u)")
                plt.plot(plot_x, plot_v, color="orange", label="Imaginary Part (v)")
                plt.plot(plot_x, plot_full, color="green", label="Probability Density |ψ|²")

            plt.xlabel("Time" if fixed.lower() == "position" else "Position (x)")
            plt.ylabel("Wave Function Value")
            plt.title("Time Dependent PINN Solution")
            plt.legend()
            plt.grid(True)

            plt.show()
        
        else:
            print(f"{inp} is not a valid command\n" \
                   "Please enter a valid command or 'Help' to see all supported commands\n")
            
def evaluate(coll_point):
    # using a match statement because ocaml was traumatizing
    match coll_point:
        case (x,t):
            # puts x and t in a tensor (pytorch array)
            x_tensor = torch.tensor([[x, t]], dtype=torch.float32)
            # does forwards propagation for you
            output = timedp_pinn_model(x_tensor)
            real_out = output[:,0:1]
            img_out = output[:,1:2]
            print(f"\nOutput: {real_out.item()}, {img_out.item()}\n")
            full_out = (real_out, img_out)
            return full_out

def residual_sqr(x):
    output = timedp_pinn_model(x)
    u = output[:,0:1]
    v = output[:,1:2]

    grad_u = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = grad_u[:,0:1]
    u_t = grad_u[:,1:2]

    grad_v = torch.autograd.grad(v, x, grad_outputs=torch.ones_like(v), create_graph=True)[0]
    v_x = grad_v[:,0:1]
    v_t = grad_v[:,1:2]

    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0][:,0:1]
    v_xx = torch.autograd.grad(v_x, x, grad_outputs=torch.ones_like(v_x), create_graph=True)[0][:,0:1]

    real_resid = u_t + v_xx
    img_resid = v_t - u_xx

    residual_sqr = (real_resid**2 + img_resid**2)
    return residual_sqr

def loss(collocation_x):
    physics_loss = torch.mean(residual_sqr(collocation_x))

    # hard coded initial condition
    x0 = torch.linspace(0,1,100)
    t0 = torch.zeros_like(x0)

    initial_points = torch.stack([x0,t0], dim=1)

    prediction = timedp_pinn_model(initial_points)

    u_pred = prediction[:,0]
    v_pred = prediction[:,1]

    psi0 = torch.nn.functional.interpolate(learned_wave.T.unsqueeze(0), size=100, mode="linear", align_corners=True).squeeze()

    momentum = initial_momentum
    u_true = psi0.squeeze()*torch.cos(momentum*x0)
    v_true = psi0.squeeze()*torch.sin(momentum*x0)

    ic_loss = (
        (u_pred-u_true)**2 +
        (v_pred-v_true)**2
    ).mean()

    t_boundary = torch.linspace(0,1,100)

    left = torch.stack([torch.zeros_like(t_boundary), t_boundary],dim=1)
    right = torch.stack([torch.ones_like(t_boundary), t_boundary],dim=1)

    left_pred = timedp_pinn_model(left)
    right_pred = timedp_pinn_model(right)

    bc_loss = (left_pred**2 + right_pred**2).mean()

    # total loss
    return physics_loss + 10*ic_loss + bc_loss
    
def gradient_update(collocation_x):
    timedp_optim.zero_grad()
    loss_tensor = loss(collocation_x)
    loss_tensor.backward()
    timedp_optim.step()
    return loss_tensor.item()

main()