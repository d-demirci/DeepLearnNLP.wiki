### See what DeepLearnNLP has learned
#### Words as Vectors
In order to learn the relationships between words, the first hidden layer turns them into multi-dimensional vectors, for which each dimension represents a characteristic. As the network's performance rises, locally optimal characteristics are chosen, without any human interference. The similarity between words can then be measured as the Euclidean distance between their vector counterparts.  
This is similar to - though of course much less elaborate than - Google's [word2vec] (https://code.google.com/p/word2vec/) open-source deep learning tool, described [here] (http://gigaom.com/2013/08/16/were-on-the-cusp-of-deep-learning-for-the-masses-you-can-thank-google-later/).  

`display_nearest_words()` can be used to get an idea of the vector space created by DeepLearnNLP.  

	>> display_nearest_words('could', model1, 5)
	can 7.20
	would 7.59
	will 7.78
	should 7.88
	might 8.01

	>> display_nearest_words('i', model1, 5)
	we 6.34
	they 6.58
	you 6.66
	he 6.87
	she 6.92


	>> display_nearest_words('for', model1, 5)
	with 8.09
	about 8.20
	to 8.31
	own 8.80
	's 8.81


	>> display_nearest_words('never', model1, 5)
	nt 7.86
	not 8.15
	i 8.24
	center 8.57
	city 8.59

	>> display_nearest_words('but', model1, 5)
	and 7.37
	, 7.38
	; 7.53
	-- 7.68
	it 7.81


	>> display_nearest_words('where', model1, 5)
	what 8.68
	when 8.70
	who 8.76
	they 8.88
	it 8.91

	>> display_nearest_words('how', model1, 5)
	what 9.06
	nt 9.18
	but 9.22
	it 9.23
	where 9.24



#### Predicting the Next Word
The machine learning task is to predict the 4th word in a phrase, given the first 3 words. I personally find the means with which this task is achieved more interesting than the end, but it's still interesting to look at the resulting performance.

`predict_next_word()` can be used to evaluate the performance.
