import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

# Decision Environment
class DecisionEnvironment:
    def __init__(self):
        # Rewards for decisions
        self.rewards = {
            0: 2,   # Decision A
            1: 5,   # Decision B (Optimal)
            2: 1    # Decision C
        }

    def step(self, action):
        reward = self.rewards[action]
        return reward


# Quantum Reinforcement Learning Agent
class QuantumRLAgent:
    def __init__(self):
        self.theta1 = np.random.uniform(0, np.pi)
        self.theta2 = np.random.uniform(0, np.pi)

    def quantum_policy(self):
        qc = QuantumCircuit(2)

        qc.ry(self.theta1, 0)
        qc.ry(self.theta2, 1)

        state = Statevector.from_instruction(qc)

        probabilities = state.probabilities()

        # Use first three states as decisions
        return probabilities[:3] / np.sum(probabilities[:3])

    def choose_action(self):
        probs = self.quantum_policy()
        action = np.random.choice([0, 1, 2], p=probs)
        return action

    def update(self, reward, action, lr=0.05):

        if action == 1:
            self.theta1 += lr * reward
            self.theta2 += lr * reward

        elif action == 0:
            self.theta1 += lr * reward

        else:
            self.theta2 -= lr * reward

        self.theta1 = np.mod(self.theta1, 2*np.pi)
        self.theta2 = np.mod(self.theta2, 2*np.pi)


# Training
env = DecisionEnvironment()
agent = QuantumRLAgent()

episodes = 500

for episode in range(episodes):

    action = agent.choose_action()

    reward = env.step(action)

    agent.update(reward, action)

    if episode % 50 == 0:
        print(f"Episode {episode}")
        print("Action:", action)
        print("Reward:", reward)
        print("Probabilities:", agent.quantum_policy())
        print("-"*40)

print("\nFinal Decision Probabilities")
print("Decision A :", agent.quantum_policy()[0])
print("Decision B :", agent.quantum_policy()[1])
print("Decision C :", agent.quantum_policy()[2])

best_decision = np.argmax(agent.quantum_policy())

print("\nBest Decision Selected:", best_decision)