CASI day 5 lecture notes: Neural networks
================
Tuomo Nieminen
update on: 2019-05-16

Introduction
============

The goal of machine learning is to find a function *f* to characterize a predictive relationship between the data *x* and some target *y*, i.e. to find an *f* for which

*f*(*x*)=*y*.

A simple example is linear regression, where

*f*(*x*)=*w*<sub>0</sub> + ∑<sub>*j* = 1, ..,*p*</sub>*x*<sub>*j*</sub>*w*<sub>*j*</sub>.

A neural network is a highly parametrized model which in theory can learn any smooth predictive relationship\* *f* : *x* → *y*.

\*See [universal approximation theory](https://en.wikipedia.org/wiki/Universal_approximation_theorem)

Structure of a neural network
=============================

Layers
------

A neural network consists of *K* layers (*L*<sub>*k*</sub>), which can be categorized to

-   An input layer (*L*<sub>1</sub>)
-   Hidden layers (*L*<sub>2</sub>, ..,*L*<sub>*K* − 1</sub>)
-   An output layer (*L*<sub>*K*</sub>)

*See fig. 18.1. in Computer age statistical inference*

Units and activations
---------------------

The layers of a neural network consist of *units*, which have *activation functions*. The outputs of the activation functions are fed to the next layer. The unit *l* in layer *k* takes as input the outputs from the previous layer, combines them via a linear function, and then applies a nonlinear transformation *g*<sub>*l*</sub> to produce outputs *a*<sub>*l*</sub><sup>(*k*)</sup>.

So, for example the output of the units in the second layer are nonlinear transormations of linear combinations of the input vector:

*z*<sub>*l*</sub><sup>(2)</sup> = *w*<sub>*l*0</sub><sup>(1)</sup> + ∑<sub>*j* = 1, ..,*p*</sub>*w*<sub>*l**j*</sub><sup>(1)</sup>*x*<sub>*j*</sub>

*a*<sub>*l*</sub><sup>(2)</sup> = *g*<sub>*l*</sub><sup>(2)</sup>(*z*<sub>*l*</sub><sup>(2)</sup>).

Transitions between layers
--------------------------

In general, the transition *L*<sub>*k* − 1</sub> → *L*<sub>*k*</sub> is given by

*z*<sup>(*k*)</sup> = *W*<sup>(*k* − 1)</sup>*a*<sup>(*k* − 1)</sup>
*a*<sup>(*k*)</sup> = *g*<sup>(*k*)</sup>(*z*<sup>(*k*)</sup>)

where *W* represents the matrix of weights from layer *L*<sub>*k* − 1</sub> to layer *L*<sub>*k*</sub>, *a*<sup>(*k*)</sup> is the entire vector of activations at layer *L*<sub>*k*</sub>, and *g*<sup>(*k*)</sup> operates elementwise.

Activation functions
--------------------

Typical choices for the nonlinear part of the activation functions are

-   Rectified linear unit (ReLU): *g*(*x*)=*m**a**x*(0, *x*)
-   Sigmoid: *g*(*x*)=1/(1 + *e*<sup>−*x*</sup>)

Without the nonlinearities, the neural network reduces to a linear model.

Example 1: Simple linear model as a neural network
--------------------------------------------------

Say we have the following model

*y* = *w*<sub>0</sub> + *w*<sub>1</sub>*x*<sub>1</sub> + *w*<sub>2</sub>*x*<sub>2</sub>.
 Let us present it as a neural network.

**Input layer**
The input layer has 2 units for inputs *x*<sub>1</sub> and *x*<sub>2</sub>.

**Hidden layers**
This network has no hidden layers at all

**Output layer**
The units in the output layer take as input the outputs of the previous layer, which in this case is the input layer (with two units). Let's call these inputs *x*<sub>1</sub> and *x*<sub>2</sub>. The output layer has a single node with the following activation:

*z* = *w*<sub>0</sub> + *w*<sub>1</sub>*x*<sub>1</sub> + *w*<sub>2</sub>*x*<sub>2</sub>

*g* = *I*(*z*)

*a* = *g*(*z*),

which is the simple linear model.

Example 2: A neural network for classification
----------------------------------------------

Say we want to predict one of 10 classes, using the data *x* as input, i.e. we want

*f*(*x*)={0, 1, ..,9}

It is generally more useful to learn the probability function

*P*(*y* = *j*|*x*), *j* = 0, 1, ..9

We will define a neural network which produces probabilities for each of the labels. In this example the output layer of the network has 10 units, one for each of the possible class labels. The final nonlinear transformation *g*<sup>(*K*)</sup> in the **output layer** is the *softmax function*

$$
g^{(K)}(z\_m^{(K)}; z^{(K)}) = \\frac{exp(z\_m^{(K)})}{\\sum\_{l = 1,..,M} exp(z\_l^{(K)})},
$$

which computes a number (probability) between zero and one, and all M of them sum to one. This is a symmetric version of the inverse link function used for multiclass logistic regression: a generalization of the sigmoid.

Fitting a neural network
========================

Train and test data
-------------------

A machine learning algorithm is usually trained by first splitting the data into train and test sets. The training data is used to fit the model and the test data is used to evaluate the model performance.

Loss function
-------------

A neural network model is a hierarchical function *f*(*x*; *W*) of the feature vector *x*, and the collection of weights *W*. A loss function is a function defined on a single data point *x*<sub>*i*</sub>, a prediction $\\hat{y}\_i = f(x\_i ; W)$ and target *y*<sub>*i*</sub>, and it measures the penalty caused by an error in the prediction. For example the square loss is given by

$$
L(f(x\_i ; W), y\_i) = (f(x\_i ; W) - y\_i)^2 = (\\hat{y}\_i - y\_i)^2.
$$

The *categorical cross-entropy* is often used as the loss function for classification problems. It is equivalent to the multinomial log likelihood. For a 10-class model it is given by

$$
L(f(x\_i ; W), y\_i) = \\sum\_{j = 0, .., 9}y\_{ij} \\cdot log (\\hat{p}\_{ij}).
$$

The negative log likelihood and categorical cross-entropy can be said to be two different interpretations of the same formula.

refs: [wikipedia](https://en.wikipedia.org/wiki/Cross_entropy#Cross-entropy_error_function_and_logistic_regression), [stackechange](https://stats.stackexchange.com/questions/198038/cross-entropy-or-log-likelihood-in-output-layer)

Cost function
-------------

A cost function defines the optimization problem to determine the optimal set of parameters in the model. A typical choice is the average loss over the training set plus some model complexity penalty (regularization):

$$
C(W) = \\frac{1}{n} \\sum\_{i = 1, .., n} L(f(x\_i ; W), y\_i) + \\lambda J(W),
$$

where *λ* is a tuning parameter for the penalty function *J*(*W*). For example, using the square loss and no penalty (*λ* = 0), the cost becomes

$$
\\frac{1}{n} \\sum\_{i = 1, .., n} (\\hat{y}\_i - y\_i)^2,
$$

also known as Ordinary Least Squares (OLS). A cost function can be derived via maximum likelihood estimation (MLE), possibly adding a penalty term. An MLE is an example of an *objective function*, a general expression for the function to optimize (maximize or minimize).

ref: [stats.stackexchange.com](https://stats.stackexchange.com/questions/179026/objective-function-cost-function-loss-function-are-they-the-same-thing)

Gradient Descent
----------------

To fit the model, the objective is to minimize the cost function with respect to the parameters (weights) *W*. There is no analytical solution, so we resort to numerical methods. An algorithm called Gradient Descent can be used to find the W which minimizes the cost function. Given the gradient *Δ**C*(*W*) of the cost function, the gradient descent update on the weights is given by

*W*<sup>(*k*)</sup> ← *W*<sup>(*k*)</sup> − *α**Δ**C*(*W*<sup>(*k*)</sup>), *k* = 1, ..., *K*,

where *α* is the learning rate. Gradient descent requires (nonzero, typically random) starting values for all the weights *W*.

Backpropagation to find the gradient of the cost function
---------------------------------------------------------

Since *f*(*x*; *W*) is defined hierarchically, the elements of *W* occur in layers, starting from the input layer. Computing the gradient is also done most naturally in layers. The backpropagation algorithm implements the chain rule for differentiation to find the gradient of the objective function.

The goal is to compute the derivative of *L*(*f*(*x*; *W*),*y*) with respect to any of the elements of *W*, for a generic input–output pair (*x*, *y*). Since the objective function is a sum of loss functions, the overall gradient will be the sum of these individual gradient elements over the training pairs (*x*<sub>*i*</sub>, *y*<sub>*i*</sub>)

*Δ**C*(*W*)=∑<sub>*i* = 1, ..,*n*</sub>*Δ**L*(*f*(*x*<sub>*i*</sub>; *W*),*y*<sub>*i*</sub>)+*Δ**λ**J*(*W*)

Stochastic gradient descent
---------------------------

Rather than process all the observations before making a gradient step, it can be more efficient to process smaller *batches* of data at a time, or even a single data point *i*. The gradient computed for a batch approximates the true gradient.

*E*\[*Δ**C*<sub>*i*</sub>(*W*)\] = *Δ**C*(*W*)

Using sub samples to compute the gradient is called stochastic gradient descent. Several passes can be made over the training set until the algorithm converges. Data is usually shuffled in between to avoid stucking to poor local minima (hence the term *stochastic*?). An *epoch* of training means that all *n* training samples have been used in gradient steps.

Types of networks
=================

Convolutional neural networks <https://ujjwalkarn.me/2016/08/11/intuitive-explanation-convnets/>

Recurrent neural networks

Autoencoders
