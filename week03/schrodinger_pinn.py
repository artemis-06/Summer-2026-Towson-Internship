import numpy as np
import matplotlib.pyplot as plt
import random
import torch
import math

x = np.linspace(-1, 1, 100)
learning_rate = 0.001
npl = 20

# new pinn structure -> two inputs and two outputs
# inputs: position and time
# outputs: wave function (the imaginary unit makes it two outputs)

pytorch_pinn_model = torch.nn.Sequential(
    torch.nn.Linear(2,npl),
    torch.nn.Tanh(),

    torch.nn.Linear(npl,npl),
    torch.nn.Tanh(),

    torch.nn.Linear(npl,2)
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
                plt.plot(plot_t, plot_u, label = "Real Plot")
                plt.plot(plot_t, plot_v, label = "Imaginary Plot")
                plt.plot(plot_t, plot_full, label = "Squared Sum (Probability Density) Plot")
            else:
                plt.plot(plot_x, plot_u, label = "Real Plot")
                plt.plot(plot_x, plot_v, label = "Imaginary Plot")
                plt.plot(plot_x, plot_full, label = "Squared Sum (Probability Density) Plot")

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
            output = pytorch_pinn_model(x_tensor)
            real_out = output[:,0:1]
            img_out = output[:,1:2]
            print(f"\nOutput: {real_out.item()}, {img_out.item()}\n")
            full_out = (real_out, img_out)
            return full_out

# COMMENT HERE GO UNDERSTAND

def residual_sqr(x):
    output = pytorch_pinn_model(x)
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
    x0 = torch.linspace(-1,1,100)
    t0 = torch.zeros_like(x0)

    initial_points = torch.stack([x0,t0], dim=1)

    prediction = pytorch_pinn_model(initial_points)

    u_pred = prediction[:,0]
    v_pred = prediction[:,1]

    u_true = torch.exp(-x0**2)
    v_true = torch.zeros_like(x0)

    ic_loss = (
        (u_pred-u_true)**2 +
        (v_pred-v_true)**2
    ).mean()

    # total loss
    return physics_loss + ic_loss
    
def gradient_update(collocation_x):
    optimizer.zero_grad()
    loss_tensor = loss(collocation_x)
    loss_tensor.backward()
    optimizer.step()
    return loss_tensor.item()

main()