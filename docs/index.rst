EEG BCI Transformer Pipeline documentation
==========================================


**EEG BCI Transformer Pipeline** is a deep learning framework designed for the **binary 
classification (left hand vs. right hand) of Motor Imagery (MI)** EEG signals 
in Brain-Computer Interface (BCI) applications.

The entire workflow, from EEG preprocessing and epoch extraction to model training and
evaluation, is built around binary MI decoding. Within this shared binary pipeline, the project
reproduces the **F_CTrans** architecture proposed by *Jin Xie et al. ("A Transformer-Based
Approach Combining Deep Learning Network and Spatial-Temporal Information for Raw EEG
Classification", IEEE TNSRE, 2022)* alongside a **modified architectural variant** of the same
network.

.. toctree::
   :maxdepth: 2
   :caption: Documentation

   overview
   api

.. toctree::
   :maxdepth: 1
   :caption: External Links

   Source code repository <https://github.com/mariasonetto01/eeg-bci-transformer-pipeline>