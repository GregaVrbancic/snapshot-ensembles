#!/bin/bash
pipenv run python train_cifar_10.py --model dn --M 6 --nb_epoch 300 --alpha_zero 0.1 --anneal cosine >> logs/DenseNet-CIFAR10-cosine-dn-6-300-01.log
pipenv run python train_cifar_10.py --model dn --M 6 --nb_epoch 300 --alpha_zero 0.1 --anneal sine >> logs/DenseNet-CIFAR10-sine-dn-6-300-01.log
pipenv run python train_cifar_10.py --model dn --M 6 --nb_epoch 300 --alpha_zero 0.1 --anneal linear >> logs/DenseNet-CIFAR10-linear-dn-6-300-01.log
pipenv run python train_cifar_10.py --model dn --M 6 --nb_epoch 300 --alpha_zero 0.2 --anneal cosine >> logs/DenseNet-CIFAR10-cosine-dn-6-300-02.log
pipenv run python train_cifar_10.py --model dn --M 6 --nb_epoch 300 --alpha_zero 0.2 --anneal sine >> logs/DenseNet-CIFAR10-sine-dn-6-300-02.log
pipenv run python train_cifar_10.py --model dn --M 6 --nb_epoch 300 --alpha_zero 0.2 --anneal linear >> logs/DenseNet-CIFAR10-linear-dn-6-300-02.log
