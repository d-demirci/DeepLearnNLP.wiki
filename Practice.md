Guides you through how to play with DeepLearnNLP to increase performance and see what it has learned.

### Step 1: get DeepLearnNLP up and running
note: you need to have Matlab installed or an Octave terminal
1) pull the DeepLearnNLP repo  
2) check out the raw data: the sentences are chopped up into 4-word phrases which are used to train the network to predict the 4-th word in a phrase  
3) open data.m  
4) type `load data.mat` into your matlab/octave terminal to organise the raw data  
5) type `fieldnames(data)` for access to the processed data files  
6) type `data.vocab` to see the (admittedly limited!) vocabulary that the network is to be trained on  
7) type `[train_x, train_t, valid_x, valid_t, test_x, test_t, vocab] = load_data(100)` to pre-process the data. this loads the data, separates it into inputs and target, and makes mini-batches of size 100 for the training set  
8) you can now start training the network! `model = train(k)` will train the network for k epochs, and assign the result to `model`  


### Step 2: Playing with DeepLearnNLP's parameters to increase performance