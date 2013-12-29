# Basics
The fundamental aspects of machine learning, focusing on pattern matching.
  ---
The motivation for machine learning is a system that if possible, and approached correctly, would be able to find the function that transforms input to output with a very high degree of accuracy. The important aspect is it's capability to find the answer.

## Techniques

 - Supervised & Unsupervised
 - Classification & Regression
 - Reinforced

### Supervised Classification Example
Let's say we need to detect a pattern from a set of known patterns using a 2-tone image of 10x10 pixels as input. The known patterns are our **target set**. That's a total possible **input set** size of 2^100. Creating a examples for each pattern in our target set we can create a **training set**. Each element in the training set is **labeled** with it's matching element in the target set.

The **training / learning phase** now uses the training data as it begins to formulate the desired function. Any result can be tested against a **test set** and using the resulting accuracy in further training.

It's supervised because the data is labeled and it's classification because there can only be one correct answer from a known set.

### Unsupervised learning with regression.
Training using **unlabeled data** let's the system find previously unknown ways of grouping the input, finding relationships (**clustering**).
If the outcome contains variables (a formula for example) it's called regression.

*To do : example.*

### Reinforced Learning

"...finding suitable actions to take in a given situation in order to maximize reward" (Bishop, *Pattern Matching and Machine Learning*, pg 3)  
Finding the result is done by a process of trial and elimination. Using a mix of **exploration** (trying out new actions) and **exploitation** (using actions that previously led to a positive outcome).

# Neural Nets
A neural net is a graph where nodes represent neurons, and edges represent synapses (or data buses).
Data travels from one end of the network to the other via the edges. 
Each neuron's output is the result of some operation on the data it receives.
The graph is made up of several layers. 
The top layer is the output layer, where each neuron represents a class known by the classifier. The output value of neuron k is the probability that the candidate being fed into the network is a member of class k.
As for the other layers, it depends. See below.

## Peceptrons
A feed-forward neural net is called a peceptron if there exist no layers between the input and output layers. In that case, the bottom  layer needs to be a vector of features from the image (eg how many right angle corners are in the image, what percentage of the pixels are green etc). These features are defined by a computer vision programmer. The machine learning consists in using the labeled to data to figure out the relative importance of the features. The relative importance is expressed as weights, which can then be used to classify better. But as you can see, the difficulty lies in specifying features correctly. This is much easier to do with facial recognition than with recognising hundreds of plant species in cluttered backgrounds.

## Deep Neural Nets
The neural net is "deep" if there exists >0 intermediate layers. These layers are called hidden layers, because they are not entirely under the programmer's control: the programmer doesn't hard-code what they do, but rather leaves it under the learning algorithm's control. What often ends up happening is that the hidden layers become feature detectors. Moreover, a higher hidden layer ends up detecting the presence of features which combine, build upon and complexify the features detected in the layer below. The top layer can be viewed as doing the same, where a class specification is a specific combination of very complex features.

With deep neural nets, the bottom layer is the input layer, where each neuron takes as input a component of the data vector. So the number of input neurons is the dimensionality of the data. Our input vector will contain at least as many dimensions as there are pixels in the image to recognise. It might also have neurons for GPS data, or for multiple images if the user is multi-querying. The dimensionality is going to be high!

Deep neural nets are a good strategy for learning features because they can learn non-linear patterns. Features are typically complex patterns, and complex patterns are typically non-linear. It was mathematically proven in 1969 that a peceptron cannot learn a non-linear pattern.


## Macro Architecures
In the nets discussed above, for any non-output-layer k, data in layer k flows to layer k+1. This flow is imposed, and defines a Feed Forward macro architecture. (macro because it's a key aspect of the architecture but lots of other aspects exist as well.) But there are actually other types of macro architecture (that we probably won't need to worry about in this project).

### Feed-Forward neural networks
       -> the ones discussed above

### Recurrent neural networks
	-> hidden layers contain directed cycle(s)
		-> creates complex dynamics, making them difficult to train (convergence issues?)
		-> lots of interest at the moment in finding efficient ways of training recurrent neural nets
			-> because v powerful if can be trained
			-> also because more biologically realistic

	-> v natural way to model sequential data
		-> connections betw hidden nodes?
		-> hidden units form a subnetwork that is very deep in time
		-> at each time step, the values of the hidden nodes determine the values of the hidden nodes of the next time step
		-> weights are constant through time
		-> all hidden nodes receive input and emit output at every time step
			-> combined with cycles, this STORES MEMORY (temporarily, but for a potentially long time)
				-> but very difficult to train them to use this ability
				-> however, recent algos have succeeded! read Ilya Sutskever (2011)

### Symmetrically connected networks
	-> for every adjacent nodes u and v, w(uv) = w(vu)
	-> symmetric networks are much easier to analyse than recurrent networks
	-> but more restricted in what they can do, because they obey an energy function
		-> cannot model cycles


## Models of Neurons
This section is not yet well written. I'll make it better if you like.

### Linear Neuron:
	-> y = b + sum(i=1:n) {x[i]*w[i]}
	-> y: output
	-> b: bias
	-> x: inputs
	-> w: weights
        -> n: number of input neurons ie neurons sending their output to the given neuron

### Binary Threshold Neuron:
	-> y = 1 if M <= b + sum(i=1:n) {x[i]*w[i]}
	       0 otherwise
	-> M is the threshold
	-> y takes a hard decision, just like biological neurons
		-> so y produces spikes
	-> x[i] is the truth value of a relevant proposition
	-> a way of combining information from many (possibly unreliable) sources of information
        -> n: number of input neurons ie neurons sending their output to the given neuron

### Rectified Linear Neuron:
	-> y = max{ 0 ; b+sum(i=1:n){x[i]*w[i]} }
                -> b can be negative!
	-> semi soft, semi hard decision making
		-> below certain threshold I jump to certainty, but above that my confidence is incremental
		-> doesn't produce spikes like a biological neuron
		-> may produce zero flow, and only ever increases flow gradually


### Logistic aka Sigmoid Neuron:
	-> y = 1 / (1 + exp(-z))
	   z = b + sum(i=0; i<n; i++) {x[i]*w[i]}
	-> uses logistic function, logistic(z)
	-> most commonly used
		-> fully differentiable
		-> bijection between ]-infinity; +infinity[ and [0;1]
		-> y(0) = 0.5
		-> gets harder and harder to convince me further
         -> computationally expensive
                -> cuda-convnet uses rectified linear neurons instead for that reason

### Stochastic Binary Neuron:
	-> P(y=1) = 1 / (1 + exp(-z))
	     P(y=0) = 1 - P(y=1)
	-> y is a Bernouilli random variable whose prob mass function is given by logistic value
	-> the number of spikes produced per time frame follows a Poisson distribution, the parameter of which is deterministic
		-> parameter is a function of logistic value

### Softmax Neuron
#### Equation
y[j] = exp(z[j])/(sum(k=1:n) {exp(z[k])}) 
this enforces sum(j=1:n) {y[j]} = 1
conveniently,   d_y/d_z = y(1-y)

#### Intuition
Suppose that in a layer, we are trying to assign probabilities to mutually exclusive classs (often the case for the output layer). We know that the sum of the layer's outputs should be 1, but we are depriving the network of this knowledge! Eg "prob class 1 is 3/4 and prob class 2 is 3/4" is a crazy answer, we ought to tell our network this somehow. We can communicate this with the softmax neuron. 

#### Limitations of squared error for training a softmax neuron
 Suppose task is classification, so for a given training case/object, value of output neuron[k] is the probability that object is of class k.
Suppose true label is k but output neuron[k] outputs the value 0.1. That's a pretty big mistake so network should be punished ie error should be high. But with squared error, error = (1-0.1)^2 = 0.81. That's tiny relative to the span of values error function can take! Weights will be under-updated, learning will be slow. We need an error function which assigns high values when diff~1, small values when diff~0.
Note however, that squared error is good for training linear neurons. Consider the absolute value between output value and target value (ie correct output value). Call this absolute value the 'diff'. In general, squared error is good for neurons with output domains such that diff can go from 0 to infinity.
With softmax neurons however, diff goes from 0 to 1.

#### Optimal error function: cross-entropy
CE = -sum(j=1:m){t[j]*log(y[j])} = H(q) + D(q||p)
Where m is the number of neurons in the layer, 
p is the discrete probability distribution (ie a pmf, probability mass function) defined by the y[j] ie the output of the layer, 
q is the discrete probability distribution defined by the t[j] ie the target output of the layer, 
H(q) is the entropy of q (a measure of the uncertainty in q as a pmf), 
D(q||p) is the Kullback-Leibler divergence of q with respect to p (a bit like a measure of the 'distance' between q and p).
Notice the very high gradient when target value = 1 and output~0.


## The Backpropagation Algorithm
The Wikipedia article on it is great. http://en.wikipedia.org/wiki/Backpropagation 
But if you want something more superficial, read on.

This supervised learning algorithm is used to train deep feed-forward neural networks. Its aim is to find values for all the weights in the network that minimise the network's prediction error (you need labeled data to compute prediction error, hence why it only works with supervised learning). As a 1st step, it efficiently estimates the partial derivative of the error with respect to every weight (ie "how much would the error increase by if I were to slightly increase the value of this weight?"). As a 2nd step, it uses these partial derivative estimates to update ie learn the weight values.

### Compute Error-Weight Partial Derivatives
This might seem straightforward: tweak the value of one weight, see how the error changes, and you've got your partial derivative with respect to that weight.  That would be called randomly perturbing weights.
But computing the error means feeding a training case through the entire network. You also need a statistically significant estimate, so you'd have to measure the error with many (typically 100) cases. You'd have to do all of that, one weight at a time (otherwise you don't know which of the weights you've simultaneously tweaked are responsible for what proportion of the error). With cuda-convnet, 60 million weights.
Geoffrey Hinton and others realised in the 80s that instead of randomly perturbing weights, you can randomly perturb the output of neurons (one by one), and use the error-neuronOutput partial derivatives to compute all of the error-weight partial derivatives (using the chain rule in calculus). In a 2-layer network of a+b neurons for example, you have a*b weights, so the efficiency gain is significant. This is the algorithm's achievement.
That's backpropagation stage 1.

### Update Weight Values (With Gradient Descent)
At every learning iteration, backpropagation computes these slopes, and uses the values to update the weights. It stops updating weights once all slopes are zero (ie no small change in the value of any weight will reduce the error). That's gradient descent.
To get the intuition for learning in general, and gradient descent specifically: given K weights and an error function, picture the K+1 dimensional space (or rather picture it for K=2!) where the vertical dimension is where the error is plotted, and all of the other dimensions are where weight values are plotted. Now picture the surface that is obtained as the weight vector spans all of its possible values. (for K=2, picture the surface as plain ground with bumps and craters here and there).
Learning is simply about finding the lowest point on that surface, ie finding the weights that minimise the error.
Graphically, backpropagation stops once the bottom of a crater has been met. But we have no idea whether this crater is the deepest one. Worse even, by default (we'll have to check whether this is also the case with cuda-convnet) the first crater to be met is the final one. Backprop doesn't explore elsewhere to see if a deeper crater can be found.
If we're lucky, the error function has only one crater. Either that, or the initial weights - the ones the network began training with - are somewhere on the slope of the deepest crater.
So the initial weights are crucial.
(And gradient descent seems pretty naive).


# Image Recognition With Deep Learning

In image recognition, the programmer can specify at the pixel level what defines each class, but that is extremely difficult and maybe even impossible. The programmer can also provide no specification whatsoever, and combine a lot of data, a  neural network with intermediate layers, and some badass learning algorithms for the classifier to learn the specification of each class from the ground up. That's deep learning.

A multi-layered neural network is a good architecture for learning features

## Deep Convolutional Neural Nets
Deep CNNs (often simply referred to as CNNs) are a type of deep neural nets. They were used by the winning teams at ImageNet 2012 and ImageNet 2013. They were used in 2012 for the first time at ImageNet and thrashed competing classifiers, which had been built by world class computer vision teams. 

### Dimension Hopping
CNNs seem to be the architecture of choice for image recognition '''with supervised learning''', because they are good at tackling dimension hopping in the data. With images, each pixel defines a dimension, and since a leaf (or any feature) can appear anywhere on the photo, this means a feature can appear in any group of dimensions. This is very difficult to deal with. For example, consider the classification task of diagnosing illnesses for medical patients based on symptom data. Imagine if the heartbeat data were to sometimes be written under the "height" section! It would be a total mess.

### Replicated Feature Detection
CNN architecture is a way of replicating feature detection across the whole image. This is done by modifying the backpropagation algorithm into forcing certain edge weights to be the same. But since one feature has to be potentially picked up anywhere on the image, and there are lots of features to detect, hidden layers (especially the lower ones) have lots of neurons. But since weights are replicated, the number of parameters to optimise isn't as high, so it doesn't make the required computation impossible.

# Our Network's Architecture
Given a training set, the performance of a neural network can be improved by adopting a specific architecture, ie choosing values for the following parameters:
- number of hidden layers
- number of neurons on each layer
- number of connections ie edges between any two neurons from adjacent layers (by default, fully connected)
- a neuron model for each neuron (ie an operation to perform on the neuron's input which determines its output)
- an error function for the output layer
- a learning algorithm (including the learning rate)
- techniques for preventing overfitting
- a distribution from which to sample initial weights (usual Gaussian with mean zero, but optimal std dev can vary)
- momentum
- ...

To give you an idea, the CNN used by Krizhevsky, Sutskever and Hinton in ImageNet 2012 (aka cuda-convnet) is described in Krizhevsky et al 2012 as follows: *60 million parameters and 650,000 neurons, consists of five convolutional layers, some of which are followed by max-pooling layers, and three fully-connected layers with a final 1000-way softmax. To make training faster, we used non-saturating neurons and a very efficient GPU implementation of the convolution operation. To reduce overfitting in the fully-connected layers we employed a recently-developed regularization method called “dropout”.*

## Ideas

### Output layer: softmax, taxon for target values
It's likely that the output layer will have softmax neurons. By definition, the sum of target output values will sum to 1, with each value contained in [0;1]. The simplest approach is to have the target value for the correct class = 1, and 0 for all others. But it might be interesting to exploit the taxonomic tree of species to assign nonzero values to classes/species which are similar to the true class/species. This might help the network to find "good" features, ie features relating to the biology of the plants (phenotypes). It might also prevent the network from punishing the use of features which are useful in many cases but were not useful in that specific case. 
For example: feature A is great for distinguishing species u from species v and w because only u has it, but it isn't great for distinguishing species u from x because they both have it. That's ok, u and x are taxonomically similar, so the target output value for class x when classifying on image of a plant from class u should not be 0, it should be 0.3. 
You might say that 0.3 is an arbitrary value. What should we use? We could use some normalised function of the distance between species u and x in the taxonomic tree. If the distance is twice the height H of the tree, the target value is 0. If the distance is zero, target value is 1. If distance is n, with 0<n<2H, the target value is n/2H. 
Or, if we think this distance metric doesn't leave enough of a gap between the correct answer and all others, we could take the square of the metric.
We wouldn't be able to use these distances as labels for a softmax, because the sum of output values needs to sum to 1. So we'd have to normalise the labels by dividing whatever distance metric we use by the sum total of distance metrics in the classifier's species.

### Backpropagation Initial Weights: discretely explore error function
Performance-wise, backpropagation's big weakness is the gradient descent's naivety. 
But backprop is fine if the initial weights are on the slope of the deepest crater.
So instead of initialising weights by randomly sampling them from the normal distribution, might it do any good to evaluate the error for, say, 1 billion sparse weight vectors (scattered on the surface), and take as initial weights those with lowest error?
The underlying assumption is that there is a high probability of being on the slope of the deepest crater given that the weights' error is lowest in a billion. This won't be the case if the surface is crazy bumpy (ie if the error function is a polynomial of high order).

### Backpropagation Initial Weights: estimate polynomial order of error function
Is there a way of efficiently estimating the order of an unknown polynomial? Eg by randomly sampling 1 billion points of the error function (aka evaluate the error for 1 billion sparse weight vectors). We could use that to calculate the probability that the local minimum found by gradient descent is the global minimum.

### Backpropagation Initial Weights: unsupervised pretraining
Read on deep learning google+ community that unsupervised pretraining can help. No idea what this consists in yet.
 . . .

# Data
Labelled photos taken by amateurs is the ideal data to look for. Discussion below.
NB1: we can't use externally sourced data for the PlantClef competition, so this data would be strictly for the app.
NB2: below are my (alexd) opinions, but I may be wrong!
  --- 

## Amateur Photos
The objective is to distinguish plants based on images taken by smartphone users. So we need to train our classifier on similar images. 
What might be our classifier's biggest challenge is segmenting the target object from the rest of the user photo. Deep learning can cope with complex tasks like that, but it needs to be given many *realistic* examples to train on. In a statistical sense, training data is *realistic* if it is randomly sampled from the same population distribution as that from which test data (that is, smartphone user photos) is sampled. If for example all of our leaf images are 2D scans of leaves on a white background, our classifier will think that an object can only ever be a leaf if it's surrounded in white, and laid perfectly flat, and will not know how to segment the leaf in a noisy environment.
So ideal data is labelled photos taken by amateurs.

:information_source: Possibility we could take high-quality labeled data and adjust to mimic the properties the photo would have, had it been taken from the average iphone user. eg. Add noise, de-noise, reduce resolution, offset the white balance and hue, over/under expose, add extra background etc @ac7513

## Labeled Data
Deep learning has proved its superiority in the ImageNet competitions, which are supervised learning challenges. If we are to use the cuda-convnet code which won these competitions, we need labeled data. Labels are discussed below. The species label is crucial, the component label is in my opinion very good for improving performance, and the other ones I am less sure about.

### Species Label
The ImageNet data contained a single class label, so I think cuda-convnet is built to deal with just that. The other labels below aren't crucial, but are likely to increase app performance.

### Category Label
Eg fruit, flower, stem, leaf, leaf-scan, bark, branch. This is provided in PlantClef data. I think these could heavily boost performance. In the ImageNet Fine-Grained challenge, you had to identify the correct plane model, or the correct dog species, from one photo only. In our case, if our classifier is uncertain about which of 3 species a given leaf belongs to, but has learnt that these 3 species have very different flowers, it could ask the user for a flower photo. I think learning different components could be great because if our classifier could only recognise leaves, there'd be only so much that querying the user for more leaf photos could do to help. Moreover, it's what botanists need to sometimes do.
Note that leaf and leaf-scan are different categories! This is really important, because in a non-scan environment, segmenting the target object is difficult, and the classifier needs to learn how to do it. Segmenting is easy in a scan environment, so we don't want these images confusing our classifier.

### Bounding Box
A bounding box is basically a square around the object that needs to be identified in the photo. 
In the ImageNet Fine-Grained challenge, bounding boxes were provided in the training data and sometimes in the test data. They help the program with segmentation.
I don't think PlantClef provide bounding boxes, so it's unlikely that external sources will. Bounding boxes are important for computer vision approaches which detect features in an image but do not know how the features piece up together in the image. I don't know about deep neural nets. But it's worth keeping in mind.
Moreover, we could enforce bounding boxes in our test data! Apps that take a photo of a face and make it look old have a preliminary stage in which the user is asked to place markers on key facial features. We could do the same with the heart of a flower, the central stem of a leaf, the trunk of a tree, or the rough contour.

### Taxon Label
The full taxon names (species, genus, family…) following as possible the most recent international taxonomical references. We might be able to create a tree graph from this data (a root node, then subsequent layer of nodes are families, then subsequent layer of nodes are genus, then subsequent layer of nodes are species etc). If our classifier is uncertain between 3 species, and 2 of those are much closer together in the tree than the 3rd species, then the 3rd one can be ruled out. Jack mentioned a paper about making use of such a graph to "make good mistakes" when the classifier can't recognise the object it's been given. I don't know how that works, but it might be worth checking out.

### Location Label
This is also provided in PlantClef data. Suppose that based on some photos from the user, our classifier is uncertain between two species which, for some reason, look very similar, but grow in completely different parts of the world. Then the user's location would help to distinguish the two. This is worth trying out, but I wonder whether the risks of overfitting are high, because for a given species, we might not have training images from every location in which the species grows. Our classifier might think a plant cannot grow in a region it's never seen it in.

### Other PlantClef Labels 
Individual Plant ID, GeographicalDistribution, PhotographerName, Date, ImageQualityRating. Any ideas how these might be useful?


##Non-Amateur Photos Still Good
There are 2 types of non-amateur photos: professional wildlife photos, and scientific scan images (or have we missed any?).

### Professional Wildlife Photos Still Good
Possibility we could take high-quality labeled data and adjust to mimic the properties the photo would have, had it been taken from the average iphone user. eg. Add noise, de-noise, reduce resolution, offset the white balance and hue, over/under expose, add extra background etc.

### Scientific Scan Images Still Good
I can think of two approaches for using scientific scan images:
- Prompt For User Scan-Like Photos
You might argue that leaf-scan images are not realistic examples of user photos. But we could prompt the user to tear off a leaf, hold it up against a uniform background (the sky, a tissue, a blank sheet of paper at home), and take a photo. I'm interested in exploring this, because scan images are very easy to segment and are likely to be plentiful and labeled.
- Generate Synthetic Leaf-Scan Images
Otherwise our classifier could learn to map leaf-wildlife images to leaf-scan images. When faced with a leaf-wildlife photo taken by a user, it would implicitly create a synthetic leaf-scan image, and extract features from that (which is like comparing the synthetic leaf-scan image to the leaf-scan images in its database). The synthetic leaf-scan image won't carry more information than the leaf-wildlife image it was mapped from, but the classifier might have more knowledge about leaf-scan images than leaf-wildlife images, if it has seen many more of them during training.



 Unlabeled Amateur Photos Still Good

We might still be able to make good use of unlabeled amateur photos. ImageNet winners / cuda-convnet uses deep convolutional networks, which have been powerful since the 90s, which are a form of supervised learning. Geoffrey Hinton has been focusing on Restricted Boltzmann Machines for the past decade, which are a form of unsupervised learning. 
As mentioned above, unsupervised learning is all about clustering. We could combine our labeled and unlabeled images into one set, and cluster that set, using each label from the labeled images to define a cluster outline. We could then assume that the unlabeled images which fall within a cluster outline have that label. 
These newly labeled images, if they are realistic examples of user photos, could help our classifier to get an idea of what a user photo is like. I think this could reduce overfitting and increase processing speed at test time, but I'm not sure.
 