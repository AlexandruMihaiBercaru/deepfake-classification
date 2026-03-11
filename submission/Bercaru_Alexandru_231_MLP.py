import numpy as np
# incarc array-urile cu pozele din fisiere
poze_train = np.load('/content/drive/MyDrive/Colab Notebooks/train_images.npy').astype(np.float32)
poze_test = np.load('/content/drive/MyDrive/Colab Notebooks/test_images.npy').astype(np.float32)
poze_validation = np.load('/content/drive/MyDrive/Colab Notebooks/validation_images.npy').astype(np.float32)

print(poze_train.shape)
print(poze_test.shape)
print(poze_validation.shape)

from skimage.transform import rotate
from skimage import io

# pentru acest model, am augmentat imaginile prin rotiri la 90, 180 si 270 de grade
# practic, am obtinut aceleasi imagini, orientate in stanga, in jos si in dreapta
# insa, am constatat ca aceasta augmentare nu a adus imbunatatiri semnificative
# asupra capacitatii de generalizare a modelului, deci am optat sa renunt la anumite seturi de imagini de antrenare rotite
# (am folosit maxim 1, pentru a nu avea un set prea mare)
lista_poze_train_rotite_90 = []
lista_poze_train_rotite_180 = []
# lista_poze_train_rotite_270 = []
for img in poze_train:
  # rotesc imaginea cu 90 de grade la stanga
  lista_poze_train_rotite_90.append(rotate(img, angle=90))
  lista_poze_train_rotite_180.append(rotate(img, angle=180))
  # lista_poze_train_rotite_270.append(rotate(img, angle=270))


poze_train_rotite_1 = np.array(lista_poze_train_rotite_90).astype(np.float32)
poze_train_rotite_2 = np.array(lista_poze_train_rotite_180).astype(np.float32)
#poze_train_rotite_3 = np.array(lista_poze_train_rotite_270).astype(np.float32)

print(poze_train_rotite_1.shape)
print(poze_train_rotite_2.shape)
#print(poze_train_rotite_3.shape)

# functia pentru citirea etichetelor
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
  dev_std = np.std(poze, axis = 0)
  imagini_normalizate = (poze - imagine_medie) / dev_std
  return imagini_normalizate

# aplicam functia de normalizare pe setul de antrenare
X_train = normalizare_poze(poze_train)
# "aplatizez" setul de antrenare, pentru a obtine pentru fiecare imagine o reprezentare liniara
X_train = X_train.reshape(X_train.shape[0], -1)
print(X_train.shape)

# aceleasi operatii sunt aplicate si seturilor de date de antrenare rotite, setului de validare si setului de testare
rotite_90_normalizate = normalizare_poze(poze_train_rotite_1)
rotite_90_normalizate = rotite_90_normalizate.reshape(rotite_90_normalizate.shape[0], -1)
print(rotite_90_normalizate.shape)

rotite_180_normalizate = normalizare_poze(poze_train_rotite_2)
rotite_180_normalizate = rotite_180_normalizate.reshape(rotite_180_normalizate.shape[0], -1)
print(rotite_180_normalizate.shape)

X_validation = normalizare_poze(poze_validation)
X_validation = X_validation.reshape(X_validation.shape[0], -1)
print(X_validation.shape)

X_test = normalizare_poze(poze_test)
X_test = X_test.reshape(X_test.shape[0], -1)
print(X_test.shape)


# definesc un Multilayer Perceptron in pytorch
import torch.nn as nn
import torch.nn.functional as F

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        # dimensiunea unui input (a unei imagini) este 100 * 100 * 3 = 30000
        # primul strat ascuns are 512 neuroni, al doilea are 256, al treilea are 64
        self.first_hidden_layer = nn.Linear(30000, 512)
        self.second_hidden_layer = nn.Linear(512, 256)
        self.third_hidden_layer = nn.Linear(256, 64)

        # ultimul strat are 5 output-uri, echivalente cu numarul de clase in care sunt clasificate datele
        self.output_layer = nn.Linear(64, 5)

    def forward(self, x):
        x = self.flatten(x)
        # pe fiecare strat, aplic functia de activare ReLU
        x = F.relu(self.first_hidden_layer(x))
        x = F.relu(self.second_hidden_layer(x))
        x = F.relu(self.third_hidden_layer(x))

        x = self.output_layer(x)
        return x


from torch.utils.data import DataLoader, TensorDataset
import torch
# creez array-urile finale, din care urmeaza sa creez dataset-urile pe care le voi trece prin retea
X_train_final = np.concatenate((X_train, rotite_90_normalizate, rotite_180_normalizate), axis = 0)
print(X_train_final.shape)
labels_train_final = np.concatenate((labels_train, labels_train, labels_train), axis = 0)
print(labels_train_final.shape)

# creez setul de antrenare si setul de validare, din datele normalizate si etichete
X_train_tensor = torch.tensor(X_train_final, dtype=torch.float32)
y_train_tensor = torch.tensor(labels_train_final, dtype=torch.long)
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

# pentru diferite rulari, am variat dimensiunea batch-ului
train_loader = DataLoader(train_dataset, batch_size = 128, shuffle = True)


X_validation_tensor = torch.tensor(X_validation, dtype=torch.float32)
y_validation_tensor = torch.tensor(labels_validation, dtype=torch.long)
validation_dataset = TensorDataset(X_validation_tensor, y_validation_tensor)

validation_loader = DataLoader(validation_dataset, batch_size = 128, shuffle = True)


# pentru diferite rulari (si in functie de dimensiunea batch-ului aleasa anterior), alegeam diferite
# rate de invatare si cream un model distinct pentru fiecare in parte
learning_rates = [0.0001, 0.0005, 0.001]
rez = {}

numar_epoci = 30
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Folosesc GPU/CPU: {device}')

for lr in learning_rates:

  print(f'===========================LEARNING RATE: {lr} =========================\n')
  model = NeuralNetwork()
  # am ales ca optimizor Stochastic Gradient Descent cu momentum (initial am pus valori mici pentru momentum,
  # deoarece nu alegeam hiperparametrii potriviti si pentru valori mari ale momentum-ului, nu minimiza loss-ul corect)
  regula_invatare = torch.optim.SGD(model.parameters(), lr = lr, momentum=0.9, weight_decay=0.0005)
  functie_loss = nn.CrossEntropyLoss()

  model.to(device)

  train_loss = []

  model.train(True)

  # antrenez pentru fiecare epoca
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

      # calculez acuratetea pe datele de antrenare
      y_pred = torch.argmax(predictie, dim=1)
      corecte_train += (y_pred == labels_batch).sum().item()


    # calculez acuratetea si loss-ul pe datele de antrenare
    average_loss = loss_epoca / len(train_loader)
    acuratete_train = corecte_train / len(y_train_tensor)
    train_loss.append(average_loss)
    if(i % 5 == 0):
      print(f'Learning rate: {lr} -> Epoca : {i} -> Acuratete train: {acuratete_train} -> Loss: {average_loss:>6f}\n')


    # verificam acuratetea pentru lr curent, pentru epoca curenta pe setul de validare
    pred_corecte, valdiation_loss = 0, 0
    model.to(device)
    model.eval()
    with torch.no_grad():
      for image_batch, labels_batch in validation_loader:
        image_batch = image_batch.to(device)
        labels_batch = labels_batch.to(device)
        predictie = model(image_batch)

        valdiation_loss += functie_loss(predictie, labels_batch).item()
        clasa_pred = torch.argmax(predictie, 1)
        numar_potriviri = (clasa_pred == labels_batch).type(torch.float).sum().item()
        pred_corecte += numar_potriviri

    # calculez acuratetea si loss-ul pe datele de test (relevante!)
    acuratete = pred_corecte / len(y_validation_tensor)
    validation_loss = valdiation_loss / len(y_validation_tensor)
    if(lr not in rez):
      rez[lr] = []
    rez[lr].append(validation_loss)


    print(f'Learning rate: {lr} -> Epoca: {i} -> Acuratete validare: {acuratete} -> Loss: {validation_loss:>6f}\n\n')
    model.train()

  #rez[lr] = max_acc_per_epoca

print(rez)


import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
indici = zip(axes, learning_rates)
for ax, lr in indici:
  pierderi = np.array(rez[lr])
  numar_epoci = np.arange(1,31)
  ax.plot(numar_epoci, pierderi)
  ax.set_title(f"Rata de invatare = {lr}")
  ax.set_xlabel("Numar de epoci")
  ax.set_ylabel("Loss")
plt.show()


def prepare_file():
  f = open('/content/drive/MyDrive/Colab Notebooks/submisie.csv', 'w')
  f.write('image_id,label\n')
  f.close()

# functie care scrie in fisierul submisie
def add_to_submission(batch_image_id, batch_predicted_classes):
  f = open('/content/drive/MyDrive/Colab Notebooks/submisie.csv', 'a')
  for i in range(len(batch_image_id)):
    f.write(batch_image_id[i] + ',' + str(batch_predicted_classes[i]) + '\n')
  f.close()


# aceasta functie o apelam doar dupa ce am rulam mai multe teste, cu diversi hiperparametri, si o apelam
# cu un model definit cu valorile hiperparametrilor care au dat cea mai buna acuratete pe setuld e validare
def antreneaza_testeaza_epoca(model_, train_loader, i, lr):
      # print(f'-----Epoca: {i}-------')
    loss_epoca, corecte_train = 0, 0

    for batch, (image_batch, labels_batch) in enumerate(train_loader):
      image_batch = image_batch.to(device)
      labels_batch = labels_batch.to(device)

      # se proceseaza imaginile prin retea
      predictie = model_(image_batch)
      # se determina functia de pierdere
      loss = functie_loss(predictie, labels_batch)

      loss_epoca += loss.item()

      regula_invatare.zero_grad()
      loss.backward() # se aplica backpropagation
      regula_invatare.step() # se actualizeaza parametrii

      # calculez acuratetea pe datele de antrenare
      y_pred = torch.argmax(predictie, dim=1)
      corecte_train += (y_pred == labels_batch).sum().item()

    average_loss = loss_epoca / len(train_loader)
    acuratete_train = corecte_train / len(y_train_tensor)
    train_loss.append(average_loss)
    if(i % 5 == 0):
      print(f'Learning rate: {lr} -> Epoca : {i} -> Acuratete train: {acuratete_train} -> Loss: {average_loss:>6f}\n')


# creez loader-ul pentru datele de test
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
# y_validation_tensor = torch.tensor(labels_validation, dtype=torch.long)
test_dataset = TensorDataset(X_test_tensor)

test_loader = DataLoader(test_dataset, batch_size = 128, shuffle = False)
print(len(test_dataset))


numar_epoci = 30
model_ok = NeuralNetwork()
regula_invatare = torch.optim.SGD(model_ok.parameters(), lr = 0.0001, momentum=0.9, weight_decay=0.0005)
functie_loss = nn.CrossEntropyLoss()
model_ok.to(device)
model_ok.train(True)

for i in range(1, numar_epoci + 1):
  y = antreneaza_testeaza_epoca(model_ok, train_loader, i, 0.0001)


prepare_file()
# obtinem predictia pt date de test: rulez pentru fiecare batch (contine doar id-uri, nu si etichetele claselor)
# si extrag, din cele 5 numere prezise, indicele pentru care s-a obtinut cea mai buna valoare.
# apoi, concatenez predictiile batch-ului curent la tensorul cu toate predictiile
y_pred = torch.tensor([], dtype=torch.long, device=device)
y_true = torch.tensor([], dtype=torch.long, device=device)

validation_loss = 0
model_ok.to(device)
model_ok.eval()
with torch.no_grad():
  # aici am modificat cu validation_loader doar pentru a obtine etichetele prezise, initial era test_loader
  for image_batch, labels_batch in validation_loader:
    image_batch = image_batch.to(device)
    labels_batch = labels_batch.to(device)
    # extragerea corecta a imaginilor (cand se foloseste test_loader):
    # image_batch = batch[0].to(device)
    predictie = model_ok(image_batch)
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
plt.title(f'Matricea de confuzie (model=NN, SGD momentum = 0.9, lr = 0.0001)')
plt.show()

