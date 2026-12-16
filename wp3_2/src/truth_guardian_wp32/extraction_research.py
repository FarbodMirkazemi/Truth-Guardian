"""Unadopted, conservative nonfactual-acknowledgment diagnostic only."""
import re
_ACK=re.compile(r'(?:Sure|Certainly)[,!]?\s+I\s+(?:can|will)\s+answer\s+(?:that|your|the)\s+question\s+based\s+on\s+the\s+(?:given|provided)\s+passages[.!]?',re.I)
def nonfactual_acknowledgment(text):
 """Full sentence must be a self-referential answering commitment, with no added fact."""
 return bool(_ACK.fullmatch(text.strip()))
