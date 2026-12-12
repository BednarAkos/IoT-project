// BLE communication for fed learning.
// Board B is the peripheral (gives weights and receives the avg), A is the central (gets B's weights, averages them with its own and sends the average).
// The weights travel in packets of 17 bytes: 1 byte packet number + 4 floats.

#ifndef COMMS_H
#define COMMS_H

#include <ArduinoBLE.h>
#include "Config.h"
#include "initial_weights.h" // for N_WEIGHTS (291)

constexpr int N_PACKETS = (N_WEIGHTS + 3) / 4;     // 4 floats per packet, rounded up
constexpr unsigned long COMMS_TIMEOUT_MS = 120000; // give up after 2 minutes

// UUIDs, the same on both boards
const char *SERVICE_UUID = "19B10010-E8F2-537E-4F6C-D104768A1214";
const char *INDEX_UUID = "19B10011-E8F2-537E-4F6C-D104768A1214";    // A writes the packet number it wants
const char *DATA_UUID = "19B10012-E8F2-537E-4F6C-D104768A1214";     // B puts that packet here
const char *PUT_UUID = "19B10013-E8F2-537E-4F6C-D104768A1214";      // A writes the packets of the average here
const char *STATUS_UUID = "19B10014-E8F2-537E-4F6C-D104768A1214";   // round for which B's weights are ready
const char *SUM_UUID = "19B10015-E8F2-537E-4F6C-D104768A1214";      // checksum of B's weights
const char *RECV_SUM_UUID = "19B10016-E8F2-537E-4F6C-D104768A1214"; // checksum of the average that B received
const char *COMMIT_UUID = "19B10017-E8F2-537E-4F6C-D104768A1214";   // A writes the round when the average is correct

// Checksum: the sum of all weights (same numbers in the same order give the same sum)
inline float sumOf(const float *weights)
{
    float sum = 0.0f;
    for (int i = 0; i < N_WEIGHTS; i++)
    {
        sum += weights[i];
    }
    return sum;
}

// Make packet number i from the weights: 1 byte number + 4 floats
inline void makePacket(const float *weights, int i, uint8_t packet[17])
{
    memset(packet, 0, 17);
    packet[0] = i;
    for (int k = 0; k < 4 && i * 4 + k < N_WEIGHTS; k++)
    {
        memcpy(packet + 1 + 4 * k, &weights[i * 4 + k], 4);
    }
}

// Copy the floats of a received packet into the weights
inline void readPacket(const uint8_t packet[17], float *weights)
{
    int i = packet[0];
    for (int k = 0; k < 4 && i * 4 + k < N_WEIGHTS; k++)
    {
        memcpy(&weights[i * 4 + k], packet + 1 + 4 * k, 4);
    }
}

// Board B
#if FEDERATED_ROLE == BOARD_B

BLEService service(SERVICE_UUID);
BLEByteCharacteristic indexChar(INDEX_UUID, BLERead | BLEWrite);
BLECharacteristic dataChar(DATA_UUID, BLERead, 17, true);
BLECharacteristic putChar(PUT_UUID, BLEWrite, 17, true);
BLEByteCharacteristic statusChar(STATUS_UUID, BLERead);
BLEFloatCharacteristic sumChar(SUM_UUID, BLERead);
BLEFloatCharacteristic recvSumChar(RECV_SUM_UUID, BLERead);
BLEByteCharacteristic commitChar(COMMIT_UUID, BLEWrite);

float weightsToSend[N_WEIGHTS];   // B's weights of this round
float receivedAverage[N_WEIGHTS]; // the average from A
volatile int committedRound = 0;  // round for which A confirmed the average

// A asked for a packet: put it in the data box
inline void onIndexWritten(BLEDevice central, BLECharacteristic characteristic)
{
    int i = indexChar.value();
    if (i >= N_PACKETS)
    {
        return;
    }
    uint8_t packet[17];
    makePacket(weightsToSend, i, packet);
    dataChar.writeValue(packet, 17);
}

// A sent a packet of the average: store it, after the last one publish the checksum
inline void onPutWritten(BLEDevice central, BLECharacteristic characteristic)
{
    uint8_t packet[17];
    putChar.readValue(packet, 17);
    if (packet[0] >= N_PACKETS)
    {
        return;
    }
    readPacket(packet, receivedAverage);
    if (packet[0] == N_PACKETS - 1)
    {
        recvSumChar.writeValue(sumOf(receivedAverage));
    }
}

// A confirmed that the average is correct
inline void onCommitWritten(BLEDevice central, BLECharacteristic characteristic)
{
    committedRound = commitChar.value();
}

// Start advertising as "FL-B"
inline void commsBegin()
{
    if (!BLE.begin())
    {
        Serial.println("BLE failed");
        while (1)
            ;
    }
    BLE.setLocalName("FL-B");
    BLE.setAdvertisedService(service);
    service.addCharacteristic(indexChar);
    service.addCharacteristic(dataChar);
    service.addCharacteristic(putChar);
    service.addCharacteristic(statusChar);
    service.addCharacteristic(sumChar);
    service.addCharacteristic(recvSumChar);
    service.addCharacteristic(commitChar);
    BLE.addService(service);
    indexChar.setEventHandler(BLEWritten, onIndexWritten);
    putChar.setEventHandler(BLEWritten, onPutWritten);
    commitChar.setEventHandler(BLEWritten, onCommitWritten);
    BLE.advertise();
}

// Local training of this round is done: offer the weights to A
inline void commsPublish(const float *weights, int round)
{
    memcpy(weightsToSend, weights, sizeof(weightsToSend));
    sumChar.writeValue(sumOf(weightsToSend));
    statusChar.writeValue((uint8_t)round); // A waits for this number
}

// Wait until A has sent the average of this round and confirmed it, false after a timeout
inline bool commsWaitForAverage(int round, float *average)
{
    unsigned long start = millis();
    while (committedRound != round)
    {
        BLE.poll(); // handle the requests from A
        if (millis() - start > COMMS_TIMEOUT_MS)
        {
            return false;
        }
    }
    memcpy(average, receivedAverage, sizeof(receivedAverage));
    return true;
}

// Board A
#else

// Read a float from a characteristic of B
inline float readFloat(BLECharacteristic &characteristic)
{
    uint8_t bytes[4] = {0};
    characteristic.read();
    characteristic.readValue(bytes, 4);
    float value;
    memcpy(&value, bytes, 4);
    return value;
}

// Find board B and connect to it, false if fail
inline bool connectToB(BLEDevice &board)
{
    BLE.scanForUuid(SERVICE_UUID);
    unsigned long start = millis();
    board = BLE.available();
    while (!board && millis() - start < 5000)
    {
        board = BLE.available();
    }
    BLE.stopScan();
    if (!board)
    {
        return false;
    }
    if (board.connect() && board.discoverAttributes())
    {
        return true;
    }
    board.disconnect();
    return false;
}

// One try of the exchange, false if B is not ready
inline bool exchangeOnce(BLEDevice &board, int round, const float *mine, float *average)
{
    BLECharacteristic indexChar = board.characteristic(INDEX_UUID);
    BLECharacteristic dataChar = board.characteristic(DATA_UUID);
    BLECharacteristic putChar = board.characteristic(PUT_UUID);
    BLECharacteristic statusChar = board.characteristic(STATUS_UUID);
    BLECharacteristic sumChar = board.characteristic(SUM_UUID);
    BLECharacteristic recvSumChar = board.characteristic(RECV_SUM_UUID);
    BLECharacteristic commitChar = board.characteristic(COMMIT_UUID);
    if (!(indexChar && dataChar && putChar && statusChar && sumChar && recvSumChar && commitChar))
    {
        return false;
    }

    // Check if B finished its local training of this round
    uint8_t status = 0;
    statusChar.read();
    statusChar.readValue(&status, 1);
    if (status != round)
    {
        return false;
    }

    // Fetch B's weights packet by packet
    float theirs[N_WEIGHTS];
    for (int i = 0; i < N_PACKETS; i++)
    {
        uint8_t wanted = i;
        uint8_t packet[17];
        if (!indexChar.writeValue(&wanted, 1) || !dataChar.read())
        {
            return false;
        }
        dataChar.readValue(packet, 17);
        if (packet[0] != i)
        {
            return false;
        }
        readPacket(packet, theirs);
    }
    if (sumOf(theirs) != readFloat(sumChar)) // compare with the checksum of B
    {
        return false;
    }

    // FedAvg of the two boards (both 300 clips)
    for (int i = 0; i < N_WEIGHTS; i++)
    {
        average[i] = (mine[i] + theirs[i]) / 2.0f;
    }

    // Send the avg to B and check that B got it
    for (int i = 0; i < N_PACKETS; i++)
    {
        uint8_t packet[17];
        makePacket(average, i, packet);
        if (!putChar.writeValue(packet, 17))
        {
            return false;
        }
    }
    if (sumOf(average) != readFloat(recvSumChar))
    {
        return false;
    }

    // Tell B that it can use the avg
    uint8_t confirmed = round;
    return commitChar.writeValue(&confirmed, 1);
}

inline void commsBegin()
{
    if (!BLE.begin())
    {
        Serial.println("BLE failed");
        while (1)
            ;
    }
}

// Exchange the weights with B: fills "average" with the FedAvg result
inline bool commsExchange(int round, const float *mine, float *average)
{
    unsigned long start = millis();
    while (millis() - start < COMMS_TIMEOUT_MS)
    {
        BLEDevice board;
        if (connectToB(board))
        {
            bool done = exchangeOnce(board, round, mine, average);
            board.disconnect();
            if (done)
            {
                return true;
            }
        }
        Serial.println("Board B not ready, trying again...");
        delay(1000);
    }
    Serial.println("Timeout waiting for Board B.");
    return false;
}

#endif

#endif // COMMS_H