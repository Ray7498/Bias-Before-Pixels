import torch
import torch.nn as nn
from tqdm import tqdm
import os

class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, loss_fn, config):
        self.config = config
        self.device = config.training['device']
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.save_path = config.training['save_path']        
        os.makedirs(self.save_path, exist_ok=True)
        self.train_losses = []
        self.val_losses = []


    def train_epoch(self):
        self.model.train()
        total_loss = 0
        for batch in tqdm(self.train_loader, desc='Training'):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            target_dist = batch['distribution'].to(self.device)           
            self.optimizer.zero_grad()
            outputs = self.model(input_ids, attention_mask)
            pred_dist, _ = outputs    
            loss = self.loss_fn(pred_dist, target_dist)    
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training['clip_grad_norm'])
            self.optimizer.step()
            total_loss += loss.item()    
        return total_loss / len(self.train_loader)


    def evaluate(self):
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Evaluation'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                target_dist = batch['distribution'].to(self.device)
                outputs = self.model(input_ids, attention_mask)
                pred_dist, _ = outputs
                loss = self.loss_fn(pred_dist, target_dist)                
                total_loss += loss.item()
        return total_loss / len(self.val_loader)


    def train(self, num_epochs):
        best_val_loss = float('inf')
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            train_loss = self.train_epoch()
            val_loss = self.evaluate()            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)           
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint('best_model.pt')
                print("Saved best model!")


    def save_checkpoint(self, filename):
        path = os.path.join(self.save_path, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config._raw
        }, path)