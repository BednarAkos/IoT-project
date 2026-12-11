# Scans for nearby Bluetooth (BLE) devices and prints their name and address.
import asyncio

from bleak import BleakScanner

# Service UUID of the ArduinoBLE "LED" example sketch
LED_SERVICE = "19b10000-e8f2-537e-4f6c-d104768a1214"


async def main():
    # Only devices that advertise this service are returned
    devices = await BleakScanner.discover(timeout=8, service_uuids=[LED_SERVICE])
    if not devices:
        print("Board not found")
    for d in devices:
        print(d.name, d.address)


asyncio.run(main())
