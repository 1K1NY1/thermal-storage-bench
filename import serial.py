import serial
import csv
from datetime import datetime

# --- CONFIGURATION ---
PORT_SERIE = 'COM9'  # Remplacez par votre port (ex: 'COM4' sur Windows, '/dev/ttyUSB0' sur Linux/Mac)
VITESSE = 115200
NOM_FICHIER = f"experience_temp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
# ---------------------

try:
    # Connexion à l'ESP32
    ser = serial.Serial(PORT_SERIE, VITESSE, timeout=1)
    print(f"Connecté à {PORT_SERIE}. Enregistrement dans '{NOM_FICHIER}'...")
    print("Appuyez sur Ctrl+C dans ce terminal pour arrêter l'enregistrement.")

    with open(NOM_FICHIER, mode='w', newline='', encoding='utf-8') as fichier_csv:
        writer = csv.writer(fichier_csv)
        
        while True:
            if ser.in_waiting > 0:
                # Lit une ligne envoyée par l'ESP32
                ligne = ser.readline().decode('utf-8', errors='ignore').strip()
                
                if ligne:
                    print(ligne) # Affiche les données en direct dans la console
                    donnees = ligne.split(',')
                    writer.writerow(donnees)
                    fichier_csv.flush() # Sauvegarde immédiatement sur le disque

except serial.SerialException:
    print(f"Erreur : Impossible d'ouvrir le port {PORT_SERIE}. Vérifiez le numéro de port ou fermez l'IDE Arduino.")
except KeyboardInterrupt:
    print(f"\nExpérience terminée ! Fichier sauvegardé sous : {NOM_FICHIER}")
finally:
    if 'ser' in locals() and ser.is_open:
        ser.close()
