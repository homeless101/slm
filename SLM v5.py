from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Choose a model
model_id = "microsoft/Phi-2"

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Load the model with 4-bit quantization to save memory
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float16,
    load_in_4bit=True
)

from datasets import load_dataset

# Load a dataset (e.g., a custom text file or from the Hugging Face Hub)
dataset = load_dataset("text", data_files={"train": "my_domain_data.txt"})

# Tokenize the dataset
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized_dataset = dataset.map(tokenize_function, batched=True)

from peft import LoraConfig, get_peft_model

# Configure LoRA settings
lora_config = LoraConfig(
    r=8, # Rank of the update matrices
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA to the model
model = get_peft_model(model, lora_config)


from trl import SFTTrainer
from transformers import TrainingArguments

# Define training arguments
training_args = TrainingArguments(
    output_dir="./phi-2-finetuned",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    optim="paged_adamw_8bit"
)

# Initialize and start the trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=tokenized_dataset["train"],
    dataset_text_field="text",
    max_seq_length=512,
    tokenizer=tokenizer,
    args=training_args,
)

trainer.train()


# Create a text generation pipeline
from transformers import pipeline
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Example generation
result = generator("Your specific prompt here", max_length=100)
print(result[0]['generated_text'])


#https://github.com/karpathy/nanoGPT
"""
how to train your own slm model in python
Training your own small language model (SLM) in Python can be achieved in two primary ways: fine-tuning a pre-trained model or building a model from scratch. For most applications, fine-tuning is the recommended approach, as it requires less data and compute power while yielding strong results. For educational or highly specific use cases, building from scratch is an invaluable learning experience. 
Option 1: Fine-tuning a pre-trained SLM (recommended)
This method adapts an existing, powerful model to your specific data and task. The Hugging Face transformers and peft libraries have made this process accessible and efficient. 
Step 1: Set up your environment
First, install the necessary Python libraries. 
sh
pip install transformers datasets accelerate peft bitsandbytes torch
Use code with caution.

Step 2: Load a pre-trained model and tokenizer
Use Hugging Face to load a small, performant base model, such as Microsoft's Phi-2 or one from the TinyLlama series. 
python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Choose a model
model_id = "microsoft/Phi-2"

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Load the model with 4-bit quantization to save memory
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float16,
    load_in_4bit=True
)
Use code with caution.

Step 3: Prepare your dataset
Load your domain-specific text data, organize it into a training and evaluation split, and tokenize it for the model. Hugging Face's datasets library simplifies this process. 
python
from datasets import load_dataset

# Load a dataset (e.g., a custom text file or from the Hugging Face Hub)
dataset = load_dataset("text", data_files={"train": "my_domain_data.txt"})

# Tokenize the dataset
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized_dataset = dataset.map(tokenize_function, batched=True)
Use code with caution.

Step 4: Use PEFT with QLoRA for efficient training
For fine-tuning on a single GPU, use Parameter-Efficient Fine-Tuning (PEFT) with QLoRA, which trains only a small percentage of the model's parameters. 
python
from peft import LoraConfig, get_peft_model

# Configure LoRA settings
lora_config = LoraConfig(
    r=8, # Rank of the update matrices
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Apply LoRA to the model
model = get_peft_model(model, lora_config)
Use code with caution.

Step 5: Train with the SFTTrainer
Hugging Face's SFTTrainer is built for supervised fine-tuning and is more user-friendly than the general Trainer. 
python
from trl import SFTTrainer
from transformers import TrainingArguments

# Define training arguments
training_args = TrainingArguments(
    output_dir="./phi-2-finetuned",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    optim="paged_adamw_8bit"
)

# Initialize and start the trainer
trainer = SFTTrainer(
    model=model,
    train_dataset=tokenized_dataset["train"],
    dataset_text_field="text",
    max_seq_length=512,
    tokenizer=tokenizer,
    args=training_args,
)

trainer.train()
Use code with caution.

Step 6: Use your fine-tuned model
After training, you can use your model to generate text. 
python
# Create a text generation pipeline
from transformers import pipeline
generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

# Example generation
result = generator("Your specific prompt here", max_length=100)
print(result[0]['generated_text'])
Use code with caution.

Option 2: Building an SLM from scratch
If your goal is educational or your domain is extremely niche, you can train a model from the ground up. This is a complex process best demonstrated by existing projects like nanoGPT. 
Step 1: Get nanoGPT
Clone the nanoGPT repository, a popular educational project for training a GPT-style model. 
sh
git clone https://github.com/karpathy/nanoGPT.git
cd nanoGPT
Use code with caution.

Step 2: Prepare your dataset
Place your training data (e.g., input.txt) in the nanoGPT directory. The example below uses the dataset preparation script for Shakespeare. 
sh
python data/shakespeare/prepare.py
Use code with caution.

Step 3: Configure and train
You can configure the model's size and training parameters in a Python script (e.g., train.py). A simple run on a small text file could be initiated as follows: 
sh
python train.py config/train_shakespeare_char.py
Use code with caution.

Step 4: Generate text
After training, use the sampling script to generate text from your new model. 
sh
python sample.py --out_dir=out-shakespeare-char
Use code with caution.

Key components of training from scratch
Tokenization: Your text is broken down into numerical tokens.
Model architecture: A Transformer-based architecture is created.
Training loop: An iterative process of forward pass, loss calculation, and backpropagation is executed.
Inference: The trained model generates new text based on a prompt. 
"""