# Bastion Classifier

A classifier that take an image / screenshot of someone inside of a Minecraft Bastion (a specific structure type) and identifies which variant it is.

Data was collected from twitch streams of runners speedrunning minecraft through MCSR Ranked (see `data_downloader.py`).

Was about to get roughly a 70% success rate on the test set with arbitrary screenshots of inside a bastion, which is okay because usually you have many frames that can be used together for an almost 100% success rate.
