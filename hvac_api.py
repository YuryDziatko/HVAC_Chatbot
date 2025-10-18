from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend communication

# Load Gemma model (adjust path to your model)
MODEL_PATH = "google/gemma-2-2b-it"  # or your local path
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    dtype=torch.float16,
    device_map="auto"
)

# Store conversation history per session (in production, use Redis/database)
conversations = {}


def create_hvac_context(hvac_info):
    """Create system context from HVAC information"""
    context = f"""You are an expert HVAC technician assistant. You are helping with the following system:
- Type: {hvac_info.get('system_type', 'Not specified')} ({hvac_info.get('category', 'Not specified')})
- Manufacturer: {hvac_info.get('company', 'Not specified')}
- Model: {hvac_info.get('model', 'Not specified')}
- Serial Number: {hvac_info.get('serial', 'Not specified')}

Provide helpful, accurate, and professional advice about this HVAC system. Focus on troubleshooting, maintenance, and best practices."""
    return context


@app.route('/api/start_session', methods=['POST'])
def start_session():
    """Initialize a new chat session with HVAC info"""
    data = request.json
    session_id = data.get('session_id')
    hvac_info = data.get('hvac_info', {})

    # Create system context
    system_context = create_hvac_context(hvac_info)

    # Store session
    conversations[session_id] = {
        'hvac_info': hvac_info,
        'context': system_context,
        'history': []
    }

    return jsonify({
        'success': True,
        'session_id': session_id,
        'message': 'Session started successfully'
    })


@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat messages"""
    data = request.json
    session_id = data.get('session_id')
    user_message = data.get('message', '')

    if session_id not in conversations:
        return jsonify({'error': 'Invalid session'}), 400

    session = conversations[session_id]

    # Build conversation for Gemma
    chat_history = session['history']

    # Format conversation for Gemma
    conversation = [
        {"role": "user", "content": session['context']},
        {"role": "assistant", "content": "I understand. I'm ready to help with this HVAC system."}
    ]

    # Add previous messages
    for msg in chat_history:
        conversation.append(msg)

    # Add new user message
    conversation.append({"role": "user", "content": user_message})

    # Tokenize and generate response
    input_ids = tokenizer.apply_chat_template(
        conversation,
        return_tensors="pt",
        add_generation_prompt=True
    ).to(model.device)

    # Generate response
    outputs = model.generate(
        input_ids,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

    # Decode response
    response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)

    # Update history
    session['history'].append({"role": "user", "content": user_message})
    session['history'].append({"role": "assistant", "content": response})

    return jsonify({
        'response': response,
        'session_id': session_id
    })


@app.route('/api/clear_session', methods=['POST'])
def clear_session():
    """Clear a chat session"""
    data = request.json
    session_id = data.get('session_id')

    if session_id in conversations:
        del conversations[session_id]

    return jsonify({'success': True})


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model': 'gemma-2-2b-it'})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

# uvicorn hvac_api:app --reload