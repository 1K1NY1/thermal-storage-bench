// acquisition_arduino.ino : lecture de 3 thermocouples K via 3 modules MAX31855.
// Sortie série (9600 bauds) au format CSV, directement exploitable par analyse.py
// (colonne E_Wh à ajouter : relevé du wattmètre, cellules vides autorisées).
//
// Câblage (Arduino Uno, SPI matériel) :
//   MAX31855  VCC -> 3,3 V (ou 5 V selon le module)   GND -> GND
//   SCK (CLK) -> D13      SO (DO / MISO) -> D12      (communs aux 3 modules)
//   CS bloc -> D10        CS plaque du fer -> D9      CS ambiante -> D8
// Bibliothèque : « Adafruit MAX31855 library » (Gestionnaire de bibliothèques).
// Ce croquis n'a pas été testé sur matériel : vérifier avec un thermocouple dans
// de l'eau glacée (0 °C) et de l'eau bouillante (~100 °C) avant l'expérience.

#include <SPI.h>
#include <Adafruit_MAX31855.h>

Adafruit_MAX31855 sondeBloc(10);
Adafruit_MAX31855 sondePlaque(9);
Adafruit_MAX31855 sondeAmbiante(8);

const unsigned long PERIODE_MS = 2000;  // une mesure toutes les 2 s
unsigned long t0;

void afficher(double valeur) {
  if (isnan(valeur)) {
    Serial.print("nan");  // thermocouple débranché ou en court-circuit
  } else {
    Serial.print(valeur, 2);
  }
}

void setup() {
  Serial.begin(9600);
  delay(500);  // laisse démarrer les MAX31855
  Serial.println("t_s,Tb_C,Tplaque_C,Tamb_C,E_Wh");
  t0 = millis();
}

void loop() {
  unsigned long maintenant = millis();
  Serial.print((maintenant - t0) / 1000.0, 1);
  Serial.print(",");
  afficher(sondeBloc.readCelsius());
  Serial.print(",");
  afficher(sondePlaque.readCelsius());
  Serial.print(",");
  afficher(sondeAmbiante.readCelsius());
  Serial.println(",");  // colonne E_Wh laissée vide
  delay(PERIODE_MS);
}
