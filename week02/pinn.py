import random
import math
import matplotlib.pyplot as plt


# initializing random values for the weights
# note this does not have any bias -> should be implemented later

# neurons per layer -> am currently keeping them consistent for simplicity
npl = 3

hidden_layer01 = [[random.random()] for i in range(npl)]
hidden_layer02 = []
for i in range(npl):
    hidden_layer02.append([random.random() for i in range(npl)])
convergence_weights = [[random.random() for i in range(npl)]]


hidden_layer01_bias = [0.0 for i in range(npl)]
hidden_layer02_bias = [0.0 for i in range(npl)]
output_bias = [0.0]

learning_rate = 0.0001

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
            #I was initially confused and thought I needed training data
            #This is leftover code from then that I can't bring myself to delete
            #collocation_x = input("Input Collocation x: ").split()
            #collocation_x = [float(x) for x in collocation_x]
            #collocation_y = input("Input Collocation y: ").split()
            #collocation_y = [float(y) for y in collocation_y]
            #training_map = dict(zip(collocation_x, collocation_y))
            #print(f"Training Map: {training_map}\n")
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
            
            print("How many times would you like the gradient to get run?")
            epoch = int(input("> "))

            ploss = loss(collocation_x)
            print(f"Initial Loss: {ploss}")

            # this is a hard coded initial condition... could probably be updated to have
            # a dynamic initial condition, but for the sake of simplicity not right now
            
            layers = [hidden_layer01, hidden_layer02, convergence_weights]
            bias_layers = [hidden_layer01_bias, hidden_layer02_bias, output_bias]

            for i in range(0,epoch):
                gradient_update(layers, bias_layers, collocation_x)

            ploss2 = loss(collocation_x)
            print(f"Initial Loss: {ploss}")
            print(f"Loss After One Pass: {ploss2}")

        elif inp.lower() == "evaluate":
            val = input("Input Value: ")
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
                analytic_y.append(math.exp(-plot_x[i]))

            plt.plot(plot_x, analytic_y, label = "Analytical Plot")

            plt.show()
        
        else:
            print(f"{inp} is not a valid command\n" \
                   "Please enter a valid command or 'Help' to see all supported commands\n")
            
def evaluate(x, debugOn = False):
    print("Evaluating...\n")

    # I know we only have one value in the input vector for this example, but 
    # I am putting it in a list so that the evaluation through each of the layers
    # is reproducible
    inp_vector = [float(x)]
    
    if debugOn:
        print(f"Hidden Layer 01: \n{hidden_layer01}\n")
        print(f"Hidden Layer 02:\n")
        for i in range(npl):
            print(f"{hidden_layer02[i]}")
        print("\n")

    layers = []
    layers.extend([inp_vector, hidden_layer01, hidden_layer02, convergence_weights])

    bias_layers = [hidden_layer01_bias, hidden_layer02_bias, output_bias]

    def eval_all_layers(layers, bias_layers):
        if debugOn:
            print("Evaluating All Layers: ")
            print(layers)
        if len(layers) > 1:
            new_inp = eval_auxiliary(layers[0], layers[1], bias_layers[0])
            if debugOn:
                print(f"New Input: {new_inp}")
                print(f"Popped: {layers[0]}")
            del layers[0]
            if debugOn:
                print(f"Popped: {layers[0]}")
            del layers[0]
            layers.insert(0,new_inp)
            if debugOn:
                print(f"Inserted: {layers[0]}")
            return eval_all_layers(layers, bias_layers[1:])
        else:
            print(f"Output: {layers[0]}\n")
            return layers[0][0]
    
    output = eval_all_layers(layers, bias_layers)

    print(f"\nOutput: {output}\n")
    return output

def eval_auxiliary(inputs, weights, biases):
    
    outputs = []

    is_output_layer = False
    if len(weights) == 1:
        is_output_layer = True

    for i in range(len(weights)):
        # I looked up how to do a dot product in python and this is what I got
        z = sum(x*y for x,y in zip(inputs, weights[i]))
        z = z + biases[i]

        if not is_output_layer:
            outputs.append(math.tanh(z))
        else:
            outputs.append(z)
    
    return outputs

# derivative for the specific equation we're trying to train the PINN for
def lossderivative(t, h=1e-5):
    return (evaluate(t+h) - evaluate(t-h)) / (2*h)

def residual_sqr(t):
    u = evaluate(t)
    du_dt = lossderivative(t)
    rsqr = (du_dt + u) * (du_dt + u)
    return rsqr

def loss(collocation_pts):
    loss = 0
    for i in collocation_pts:
        loss = loss + residual_sqr(i)
    return loss + (evaluate(0) - 1)*(evaluate(0) - 1)

def gradient_update(layers, biases, collocation_x):
    h = 1e-5
    for i in range(len(layers)):
        for j in range(len(layers[i])):
            for k in range(len(layers[i][j])):
                original_weight = layers[i][j][k]
                lweight = original_weight - h
                layers[i][j][k] = lweight
                lloss = loss(collocation_x)
                hweight = original_weight + h
                layers[i][j][k] = hweight
                hloss = loss(collocation_x)

                gradient = (hloss - lloss)/(2*h)

                layers[i][j][k] = original_weight
                layers[i][j][k] -= learning_rate * gradient
    for i in range(len(biases)):
        for j in range(len(biases[i])):
            original_bias = biases[i][j]
            biases[i][j] = original_bias - h
            lloss = loss(collocation_x)
            biases[i][j] = original_bias + h
            hloss = loss(collocation_x)

            gradient = (hloss - lloss)/(2*h)

            biases[i][j] = original_bias
            biases[i][j] -= learning_rate * gradient

main()

