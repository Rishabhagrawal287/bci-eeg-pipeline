import zmq

# ZeroMQ context
ctx = zmq.Context()

# Subscriber socket
sock = ctx.socket(zmq.SUB)
sock.connect("tcp://localhost:5557")  # pipeline_server publishes here
sock.setsockopt_string(zmq.SUBSCRIBE, '')

print("Result listener started. Waiting for predictions...")

while True:
    msg = sock.recv_pyobj()

    state = msg.get("state", "Unknown")
    confidence = msg.get("confidence", 0.0)
    bands = msg.get("bands", {})

    print("-" * 50)
    print(f" Mental State : {state}")
    print(f" Confidence   : {confidence}")
    print(f" Band Powers :")
    for band, value in bands.items():
        print(f"   {band:<6} → {value:.4f}")