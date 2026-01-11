# 🧠 Neural Network from Scratch (No Frameworks)

A pure Python/NumPy implementation of a Backpropagation Neural Network. 
No TensorFlow, No PyTorch. Just math.

## 🎯 The Goal
To demystify Deep Learning by implementing the core algorithms manually:
1.  **Forward Propagation:** Matrix multiplication and Activation functions.
2.  **Backpropagation:** Calculating gradients via the Chain Rule.
3.  **Optimization:** Gradient Descent parameter updates.

## 🧮 The Architecture (XOR Solver)
* **Input Layer:** 2 Neurons
* **Hidden Layer:** 2 Neurons (Sigmoid Activation)
* **Output Layer:** 1 Neuron (Sigmoid Activation)

## 📝 Key Implementation Details
### Forward Pass
$$Z = X \cdot W + b$$
$$A = \sigma(Z)$$

### Backpropagation (Chain Rule)
We calculate the error ($\delta$) and propagate it backward:
$$\delta_{output} = (y - \hat{y}) \cdot \sigma'(\hat{y})$$
$$W_{new} = W_{old} + (X^T \cdot \delta_{output}) \cdot \alpha$$

## 🚀 Usage
Run `neural_network.py` to train the model on the XOR dataset.
