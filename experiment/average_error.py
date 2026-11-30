import os
from experiment.Approx_GCD_Analysis  import number_of_trials

def comput_average(file_name, number_of_trials):
    file = open(file_name, "r")
    lines = file.readlines()
    file.close()
    balanced = 0
    right = 0
    left = 0

    current = 0
    """"" we want to read  lines till we see a '(' where we want to check what letter comes after it. 
    if letter is B, call average_calc with Balanced and the input (break line to next and search from there
    for every  gate 15: xxxxxxxxx and add them."""
    for i, line in enumerate(lines):
        if line.startswith('b'):
            print(lines[i + 1].split("is")[1])

            error = int(lines[i+1].split("is ")[1])
            balanced= error

        elif line.startswith('l'):
            print(lines[i + 1].split("is")[1])

            error = int(lines[i + 1].split("is ")[1])
            left = error
        elif line.startswith('r'):
            error = int(lines[i + 1].split("is ")[1])
            right = error





    average_B = balanced / number_of_trials
    average_L = left / number_of_trials
    average_R = right / number_of_trials

    print("average B:", average_B)
    print("average_L:", average_L)
    print("average_R:", average_R)

    ratio1 = average_R / average_L
    ratio2 = average_R / average_B
    ratio3 = average_B / average_L
    print("ratio between R and L:", ratio1)
    print("ratio between R and B:", ratio2)
    print("ratio between B and L:", ratio3)

if __name__ == "__main__":
    file_name = os.path.basename("outputs.txt")
    print("number of trails", number_of_trials)
    comput_average(file_name, number_of_trials)



