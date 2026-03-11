
import numpy as np
from skimage.transform import rotate
from skimage import io
from torch.utils.data import DataLoader, TensorDataset
import torch
from PIL import Image, ImageEnhance, ImageFilter
import random


# incarc array-urile cu pozele din fisiere
poze_train = np.load('/content/drive/MyDrive/Colab Notebooks/train_images.npy').astype(np.float32)
poze_test = np.load('/content/drive/MyDrive/Colab Notebooks/test_images.npy').astype(np.float32)
poze_validation = np.load('/content/drive/MyDrive/Colab Notebooks/validation_images.npy').astype(np.float32)

print(poze_train.shape)
print(poze_test.shape)
print(poze_validation.shape)



# functie care primeste ca argument o poza sub forma unui array numpy si aplica diverse transformari
# returneaza un array numpy, ce reprezinta poza augmentata
def augmenteaza(poza_np):
    poza = Image.fromarray(poza_np, 'RGB')

    # rotatie orizontala / verticala aleatoare
    if random.random() > 0.5:
        poza = poza.transpose(Image.FLIP_LEFT_RIGHT)
    else:
        poza = poza.transpose(Image.FLIP_TOP_BOTTOM)

    # rotatie sub un unghi generat aleator
    angle = random.uniform(-60, 60)
    poza = poza.rotate(angle, fillcolor=(0, 0, 0))

    # modificarea saturatiei
    cul = ImageEnhance.Color(poza)
    poza = cul.enhance(random.uniform(0.5, 1.5))

    # aduagare de zgomot
    if random.random() > 0.5:
        poza = poza.filter(ImageFilter.BLUR)

    # transform imaginea inapoi in numpy array
    return np.array(poza)


lista_poze_rotite_90 = [rotate(img, angle=90) for img in poze_train]
# lista_poze_rotite_180 = [rotate(img, angle=180) for img in poze_train]
# lista_poze_rotite_270 = [rotate(img, angle=270) for img in poze_train]

# generez un zgomot folosindu-ma de o distributie gaussiana, pe care il adaug la pozele rotite
# apoi ma asigur ca valorile raman in intervalul [0,255]
# in varianta finala am renuntat la aceasta metoda

# poze_rotite_180 = np.clip((np.array(lista_poze_rotite_180) +
#                            np.random.normal(0, 25, (poze_train.shape))),
#                           0, 255).astype(np.float32)
# poze_rotite_270 = np.clip((np.array(lista_poze_rotite_270) +
#                            np.random.normal(0, 50, (poze_train.shape))),
#                           0, 255).astype(np.float32)
poze_rotite_90 = np.clip((np.array(lista_poze_rotite_90) +
                          np.random.normal(0, 50, (poze_train.shape))),
                         0, 255).astype(np.float32)

# print(poze_rotite_180.shape)

# am ales si alta modalitate de augmentare, in afara de rotirea la 180 de grade, folosindu-ma
# de functionalitatile din modulul PIL: aplic rotiri la un anumit unghi, modific saturatia si adaug zgomot

lista_poze_aug = [augmenteaza(img) for img in poze_train]
poze_aug = np.array(lista_poze_aug)

print(poze_aug.shape)


import random
import math
import matplotlib.pyplot as plt

idx = math.floor(random.random() * 12500)
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
poza_normala = np.array(poze_train[idx], dtype = np.uint8)
poza_rotita_zgomot = np.array(poze_rotite_90[idx], dtype = np.uint8)
poza_augmentata = np.array(poze_aug[idx], dtype = np.uint8)
poze = [poza_normala, poza_rotita_zgomot, poza_augmentata]

for i in range(3):
  axes[i].imshow(poze[i])
  axes[i].axis('off')
  axes[i].set_title(f"Poza normală (index = {idx})" if i == 0 else "Poza cu zgomot" if i == 1 else "Poza augmentată")

plt.show()


# pentru citirea label-urilor
def citeste_id_etichete(nume_fisier, are_etichete = True):
    f = open(nume_fisier)
    if are_etichete:
        # obtin o lista de liste de forma [<id_poza>, <y_train>], y_train fiind string
        continut_fisier = [item.split(',') for item in f.read().split('\n')[1:]]
        # pe prima coloana se afla id-urile imaginilor, iar pe a doua coloana sunt clasele
        # le salvez in array-uti separate
        id_imagini = np.array(continut_fisier)[:, 0:1].flatten()
        etichete_imagini = np.array(continut_fisier)[:, 1:2].astype(int).flatten()

        f.close()
        return id_imagini, etichete_imagini
    else:
        continut_fisier = [item for item in f.read().split('\n')[1:]]
        id_imagini = np.array(continut_fisier).flatten()

        f.close()
        return id_imagini


id_train_images, labels_train = citeste_id_etichete('/content/drive/MyDrive/Colab Notebooks/train.csv')
print(labels_train.shape)

id_validation_images, labels_validation = citeste_id_etichete('/content/drive/MyDrive/Colab Notebooks/validation.csv')
print(labels_validation.shape)

id_test_images = citeste_id_etichete('/content/drive/MyDrive/Colab Notebooks/test.csv', are_etichete=False)
print(id_test_images.shape)


# functie care normalizeaza datele
def normalizare_poze(poze):
  imagine_medie = np.mean(poze, axis = 0)
  # dev_std = np.std(poze, axis = 0)
  imagini_normalizate = poze - imagine_medie
  return imagini_normalizate

# aplicam functia pe seturile de antrenare, validare si test
subseturi_poze_train = [poze_train, poze_rotite_90, poze_aug]#, poze_rotite_180, poze_rotite_270]
poze_normalizate = []

for subset in subseturi_poze_train:
  X = normalizare_poze(subset)
  poze_normalizate.append(X)

X_train = np.concatenate(poze_normalizate, axis = 0)

print(X_train.shape)

# X_train_rotite = normalizare_poze(poze_rotite_180)
# print(X_train_rotite.shape)

X_validation = normalizare_poze(poze_validation)
print(X_validation.shape)

X_test = normalizare_poze(poze_test)
print(X_test.shape)


# permut dimensiunile vectorului, astfel incat numarul de canale sa fie a doua dimensiune (necesar pentru CNN)
X_train_final = np.transpose(X_train, (0, 3, 1, 2))
print(X_train_final.shape)

# intrucat X_train contine aceleasi imagini (augmentate) de 3 ori, concatenez etichete, pentru a avea vectori de dimensiuni egale
y_train_final = np.concatenate((labels_train, labels_train, labels_train), axis = 0)
print(y_train_final.shape)

# creez setul de antrenare si setul de validare din datele normalizate si etichete
X_train_tensor = torch.tensor(X_train_final, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_final, dtype=torch.long)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

train_loader = DataLoader(train_dataset, batch_size = 128, shuffle = True)

X_validation_final = np.transpose(X_validation, (0, 3, 1, 2))
print(X_validation_final.shape)

X_validation_tensor = torch.tensor(X_validation_final, dtype=torch.float32)
y_validation_tensor = torch.tensor(labels_validation, dtype=torch.long)
validation_dataset = TensorDataset(X_validation_tensor, y_validation_tensor)

validation_loader = DataLoader(validation_dataset, batch_size = 128, shuffle = True)

# creez loader-ul pentru datele de test
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
# y_validation_tensor = torch.tensor(labels_validation, dtype=torch.long)
test_dataset = TensorDataset(X_test_tensor)

test_loader = DataLoader(test_dataset, batch_size = 128, shuffle = False)
print(len(test_dataset))


import torch.nn as nn
import torch.nn.functional as F
class myCNN(nn.Module):
  def __init__(self, nr_clase):
    super(myCNN, self).__init__()

    # PRIMA SECVENTA DE STRATURI: CONV -> CONV -> NORM -> MAXPOOL
    self.conv1 = nn.Conv2d(in_channels = 3, out_channels = 32, kernel_size=(3,3), stride=(1,1), padding=(1,1))
    # dimensiune output: (32, 100, 100)
    self.relu1 = nn.ReLU()

    self.conv2 = nn.Conv2d(in_channels = 32, out_channels = 64, kernel_size=(5,5), stride=(1,1), padding=(2,2))
    self.bn2 = nn.BatchNorm2d(64)
    # output: (64, 100, 100)
    self.relu2 = nn.ReLU()

    self.maxpool1 = nn.MaxPool2d(kernel_size=(2,2), stride=(2,2))
    # output: (64, 50, 50)


    # A DOUA SECVENTA DE STRATURI: CONV -> CONV -> NORM -> AVGPOOL
    self.conv3 = nn.Conv2d(in_channels = 64, out_channels = 128, kernel_size=(3,3), stride=(1,1), padding=(1,1))
    self.relu3 = nn.ReLU()
    # output: (128, 50, 50)

    self.conv4 = nn.Conv2d(in_channels = 128, out_channels = 256, kernel_size=(5,5), stride=(1,1), padding=(2,2))
    self.bn4 = nn.BatchNorm2d(256)
    # output: (256, 50, 50)
    self.relu4 = nn.ReLU()

    self.pool2 = nn.AvgPool2d(kernel_size=(3,3), stride=(2,2))
    # output: (256, 24, 24)

    # numar features: 256 * 24 * 24
    # definesc straturi fully connected, cu functia de activare ReLU. Dupa fiecare, aplic un dropout
    self.fully_con1 = nn.Linear(in_features=256 * 24 * 24, out_features=512)
    self.relu5 = nn.ReLU()
    self.dropout1 = nn.Dropout(0.3)

    self.fully_con2 = nn.Linear(in_features = 512, out_features = 128)
    self.relu6 = nn.ReLU()
    self.dropout2 = nn.Dropout(0.5)

    self.fully_con3 = nn.Linear(in_features = 128, out_features = nr_clase)

  def forward(self, x):
    x = self.conv1(x)
    x = self.relu1(x)

    x = self.conv2(x)
    x = self.bn2(x)
    x = self.relu2(x)
    x = self.maxpool1(x)

    x = self.conv3(x)
    x = self.relu3(x)

    x = self.conv4(x)
    x = self.bn4(x)
    x = self.relu4(x)
    x = self.pool2(x)

    x = x.reshape(x.shape[0], -1)
    x = self.fully_con1(x)
    x = self.relu5(x)

    x = self.fully_con2(x)
    x = self.relu6(x)

    x = self.fully_con3(x)

    return x


learning_rates = [0.01]
# pentru unele modele, am aplicat early stopping, pentru altele nu
# am constatat ca uneori, desi loss-ul pe validare varia destul de mult, acuratetea continua sa creasca
epoci_early_stopping = 5
rez = {}

numar_epoci = 40
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Folosesc GPU/CPU: {device}')
for lr in learning_rates:
  best_loss = float('inf')
  epochs_no_improvement = 0
  early_stopping = False

  print(f'===========================LEARNING RATE: {lr} =========================\n')
  model = myCNN(nr_clase=5)

  regula_invatare = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005)
  scheduler = torch.optim.lr_scheduler.StepLR(regula_invatare, step_size=10, gamma=0.1)
  functie_loss = nn.CrossEntropyLoss(label_smoothing=0.5)

  model.to(device)
  model.train(True)

  train_loss = []

  for i in range(1, numar_epoci + 1):

    # print(f'-----Epoca: {i}-------')
    loss_epoca, corecte_train = 0, 0

    for batch, (image_batch, labels_batch) in enumerate(train_loader):
      image_batch = image_batch.to(device)
      labels_batch = labels_batch.to(device)

      # se proceseaza imaginile prin retea
      predictie = model(image_batch)
      # se determina functia de pierdere
      loss = functie_loss(predictie, labels_batch)

      loss_epoca += loss.item()

      regula_invatare.zero_grad()
      loss.backward() # se aplica backpropagation
      regula_invatare.step() # se actualizeaza parametrii


      y_pred = torch.argmax(predictie, dim=1)
      corecte_train += (y_pred == labels_batch).sum().item()

    # calculez acuratetea pentru setul de antrenare
    average_loss = loss_epoca / len(train_loader)
    acuratete_train = corecte_train / len(y_train_tensor)
    train_loss.append(average_loss)
    if(i % 3 == 0):
      print(f'Learning rate: {lr} -> Epoca : {i} -> Acuratete train: {acuratete_train} -> Loss: {average_loss:>6f}\n')

    # verificam acuratetea pentru lr curent, pentru epoca curenta pe setul de validare
    pred_corecte, valdiation_loss = 0, 0
    model.to(device)
    model.eval() # setez pentru a evalua acuratetea
    with torch.no_grad(): # dezactivez calcularea gradientilor
      for image_batch, labels_batch in validation_loader:
        image_batch = image_batch.to(device)
        labels_batch = labels_batch.to(device)
        predictie = model(image_batch)

        valdiation_loss += functie_loss(predictie, labels_batch).item()
        clasa_pred = torch.argmax(predictie, 1)
        numar_potriviri = (clasa_pred == labels_batch).type(torch.float).sum().item()
        pred_corecte += numar_potriviri

    # calculez acuratetea pentru setul de validare
    acuratete = pred_corecte / len(y_validation_tensor)
    validation_loss = valdiation_loss / len(y_validation_tensor)

    if validation_loss < best_loss:
      best_loss = validation_loss
      epochs_no_improvement = 0
    else:
      epochs_no_improvement += 1

    print(f'Learning rate: {lr} -> Epoca: {i} -> Acuratete validare: {acuratete} -> Loss: {validation_loss:>6f}')

    if epochs_no_improvement == epoci_early_stopping:
      print(f'Early stopping at epoch {i}')
      break

    scheduler.step()
    model.train() # reactivez modul de antrenare


  rez[lr] = train_loss



def prepare_file():
  f = open('/content/drive/MyDrive/Colab Notebooks/submisie.csv', 'w')
  f.write('image_id,label\n')
  f.close()

def add_to_submission(batch_image_id, batch_predicted_classes):
  f = open('/content/drive/MyDrive/Colab Notebooks/submisie.csv', 'a')
  for i in range(len(batch_image_id)):
    f.write(batch_image_id[i] + ',' + str(batch_predicted_classes[i]) + '\n')
  f.close()



# creez loader-ul pentru datele de test
print(X_test.shape)
X_test_final = np.transpose(X_test, (0, 3, 1, 2))
print(X_test_final.shape)
X_test_tensor = torch.tensor(X_test_final, dtype=torch.float32)
# y_validation_tensor = torch.tensor(labels_validation, dtype=torch.long)
test_dataset = TensorDataset(X_test_tensor)

test_loader = DataLoader(test_dataset, batch_size = 64, shuffle = False)
print(len(test_dataset))


prepare_file()
# obtinem predictia pt date de test
y_pred = torch.tensor([], dtype=torch.long, device=device)
y_true = torch.tensor([], dtype=torch.long, device=device)

model.to(device)
model.eval()
with torch.no_grad():
  # aici am modificat cu validation_loader doar pentru a obtine etichetele prezise, initial era test_loader
  for image_batch, labels_batch in validation_loader:
    image_batch = image_batch.to(device)
    labels_batch = labels_batch.to(device)
    # extragerea corecta a imaginilor (cand se foloseste test_loader):
    # image_batch = batch[0].to(device)
    predictie = model(image_batch)
    clasa_pred = torch.argmax(predictie, 1)
    y_pred = torch.cat((y_pred, clasa_pred), dim=0)
    y_true = torch.cat((y_true, labels_batch), dim=0)
    valdiation_loss += functie_loss(predictie, labels_batch).item()

validation_loss = valdiation_loss / len(y_validation_tensor)
print(f'Loss pe setul de validare: {validation_loss}')
# transform tensorul care contine etichetele prezise in array numpy
y_pred_np = y_pred.cpu().numpy()
y_true_np = y_true.cpu().numpy()
# add_to_submission(id_test_images, y_pred_np)


# matricea de confuzie
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
conf_mat = confusion_matrix(y_true_np, y_pred_np, labels=np.array([0,1,2,3,4]))

disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels=np.array([0,1,2,3,4]))

disp.plot()
plt.show()

