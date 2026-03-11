import numpy as np
from skimage import io

# am incarcat arhive cu imaginile de antrenare, validare si testare in environmentul Google Colab,
# pentru a reduce timpul de acces
# from google.colab import files
uploaded = files.upload()

# am dezarhivat imaginile
# get_ipython().system('unzip train.zip -d train')
# get_ipython().system('unzip validation.zip -d validation')
# get_ipython().system('unzip test.zip -d test')

# functie care primeste ca input o cale catre un fisier .csv si un flag care imi indica ce tip de date
# vreau sa citesc (date de antrenare/validare care au etichete, sau date de test, care nu au)
def citeste_id_etichete(nume_fisier, are_etichete = True):
    f = open(nume_fisier)
    if are_etichete:
        # obtin o lista de liste de forma [<id_poza>, <y_train>], y_train fiind string
        continut_fisier = [item.split(',') for item in f.read().split('\n')[1:]]
        # pe prima coloana se afla id-urile imaginilor, iar pe a doua coloana sunt clasele
        # le salvez in array-uri separate
        id_imagini = np.array(continut_fisier)[:, 0:1].flatten()
        etichete_imagini = np.array(continut_fisier)[:, 1:2].astype(int).flatten()

        f.close()
        return id_imagini, etichete_imagini
    else:
        # pe acest caz, fiecare linie din fisier continea un singur id
        continut_fisier = [item for item in f.read().split('\n')[1:]]
        id_imagini = np.array(continut_fisier).flatten()

        f.close()
        return id_imagini

# apelez functia pentru fiecare set de date in parte
id_train_images, labels_train = citeste_id_etichete('/content/drive/MyDrive/Colab Notebooks/train.csv')
print(id_train_images.shape)
print(labels_train.shape)

id_validation_images, labels_validation = citeste_id_etichete('/content/drive/MyDrive/Colab Notebooks/validation.csv')
print(id_validation_images.shape)
print(labels_validation.shape)

id_test_images = citeste_id_etichete('/content/drive/MyDrive/Colab Notebooks/test.csv', are_etichete = False)
print(id_test_images.shape)


import pathlib
from skimage.transform import rotate
# absolute_path = str(pathlib.Path().resolve())

# citesc imaginile, pe fiecare in parte o rotesc, creez doua array-uri cu imaginile de antrenare
lista_poze_train = []
lista_poze_train_rotite = []
for id in id_train_images:
    path_imagine = 'train/train/' + id + '.png'
    img = io.imread(path_imagine)
    lista_poze_train.append(img)
    # rotesc imaginea cu 90 de grade la stanga
    lista_poze_train_rotite.append(rotate(img, angle=90))
poze_train = np.array(lista_poze_train).astype(np.float32)
poze_train_rotite = np.array(lista_poze_train_rotite).astype(np.float32)

# print(poze_train[0])
print(poze_train.shape)

# citesc imaginile de validare (ele nu necesita augmentare)
lista_poze_validare = []
for id in id_validation_images:
    path_imagine = 'validation/validation/' + id + '.png'
    img = io.imread(path_imagine)
    lista_poze_validare.append(img)
poze_validare = np.array(lista_poze_validare).astype(np.float32)

# citesc imaginile de test
lista_poze_test = []
for id in id_test_images:
    path_imagine = 'test/test/' + id + '.png'
    img = io.imread(path_imagine)
    lista_poze_test.append(img)
poze_test = np.array(lista_poze_test)

print(poze_validare.shape)
print(poze_test.shape)



# am salvat seturile de antrenare, validare si testare in fisiere cu extensia .npy, pentru o incarcare cat mai rapida
# practic, o imagine va fi un array cu dimensiunile (100, 100, 3) (100 x 100 = dimensiunea in pixeli, 3 = nr de canale)
np.save('/train_images.npy', poze_train)
print('Saved training images')
np.save('/validation_images.npy', poze_validare)
print('Saved validation images')
np.save('/test_images.npy', poze_test)
print('Saved test images')


import matplotlib.pyplot as plt
from PIL import Image
import random
import math

idx = math.floor(random.random() * 12500)
print(f'index: {idx}')
poza = np.array(poze_train[idx], dtype = np.uint8)
print(poza.shape)

plt.imshow(poza, interpolation='nearest')
plt.title(f"Poza: {idx}")
plt.show()


red, green, blue = poza[:,:,0], poza[:,:,1], poza[:,:,2]

red_pix = red.flatten()
green_pix = green.flatten()
blue_pix = blue.flatten()

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes = axes.ravel()
for pix, cul, ax in zip([red_pix, green_pix, blue_pix], ['red', 'green', 'blue'], axes):
  ax.hist(pix, bins=256, density=False, color=cul, alpha=0.8)

  ax.set_title(f'Histograma imaginii {idx} - {cul}')
  ax.set_ylabel('Numar pixeli')
  ax.set_xlabel('Valoarea')

plt.tight_layout()
plt.show()


# import cv2
# functie care primeste ca input un array de imagini (100, 100, 3) si o dimensiune tinta
# si aplica un algoritm de reducere a dimensiunii, folosind metoda de interpolare INTER_AREA
# acest algoritm va aduce dimensiunile pixelilor in intervalul [0,1], deci nu ese
def reducere_dimensiune(poze, target_dim):
    return np.array([cv2.resize(poza, target_dim, interpolation=cv2.INTER_AREA) for poza in poze])


# pentru o normalizare (standardizare) mai rapida, impart setul de antrenare in 4 segmente (batch-uri)
batches_poze_normale = np.array_split(poze_train, 4)
batches_poze_rotite = np.array_split(poze_train_rotite, 4)
imagini_norm = []
imagini_rotite = []
for i in range(4):

  imagine_medie = np.mean(batches_poze_normale[i], axis = 0)
  dev_std = np.std(batches_poze_normale[i], axis = 0)
  segment_norm = (batches_poze_normale[i] - imagine_medie) / (dev_std + 1e-8)

  # aici am incercat mai multe variante, reducerea dimensiunii am aplicat-o deoarece
  # aveam un numar semnificativ de feature-uri pentru antrenare, iar aceasta dura mult
  # (initial foloseam propriul hardware, mai limitat)
  # am testat, de asemenea, acuratetea folosind atat un set "augmentat" prin rotire
  # (pana la urma am optat sa renunt in varianta finala), cat si doar setul de date de antrenare
  segment_redus = reducere_dimensiune(segment_norm, (50, 50))
  # segment_rotit_redus = reducere_dimensiune(batches_poze_rotite[i], (50, 50))

  # imagini_rotite.extend(segment_rotit_redus)
  imagini_norm.extend(segment_redus)

imagini_norm = np.array(imagini_norm)
# imagini_rotite = np.array(imagini_rotite)

print(imagini_norm.shape)

# all_images_train = np.concatenate((imagini_norm, imagini_rotite), axis = 0)

# redimensionez datele de antrenare, intrucat modelul SVM permite doar array-uri 2D, de forma
# (numar_exemplare, numar_features), iar pana in acest moment foloseam array-uri 4D
X_train = imagini_norm.reshape(imagini_norm.shape[0], -1)
print(X_train.shape)


# aplic standardizarea si redimensionarea si pentru setul de validare
imagine_medie = np.mean(poze_validare, axis = 0)
dev_std = np.std(poze_validare, axis = 0)
imagini_norm = (poze_validare - imagine_medie) / (dev_std + 1e-8)
X_validation = reducere_dimensiune(imagini_norm, (50, 50))
X_validation = X_validation.reshape(X_validation.shape[0], -1)
print(X_validation.shape)


from sklearn import svm
from sklearn.svm import LinearSVC
# from sklearn.decomposition import IncrementalPCA


print(labels_train.shape)

# folosesc modelul SVM cu kernel liniar pentru antrenare
svm_model = svm.SVC(C = 5, kernel='rbf', gamma='auto')
svm_model.fit(X_train, labels_train)
y_pred = svm_model.predict(X_validation)


# functie care calculeaza acuratetea
def acuratete(y_true, y_pred):
    return np.size(np.where(y_true == y_pred)) / np.size(y_true)

acc = acuratete(labels_validation, y_pred)
print(f'Acuratetea pe datele de validare: {acc}')


# pentru matricea de confuzie
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
conf_mat = confusion_matrix(labels_validation, y_pred, labels=svm_model.classes_)

disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels=svm_model.classes_)

disp.plot()
plt.title(f'Matricea de confuzie (model=SVM, kernel=rbf, C=5.0)')
plt.show()

