import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


from src.constants import ATTRIBUTE_BY_NUM_CLASSES, ATTRIBUTES


def load_and_preprocess_data(data: pd.DataFrame, num_classes: int = 2) -> pd.DataFrame:
    """Load and preprocess the unified dataset."""
    category_cols = ATTRIBUTES[ATTRIBUTE_BY_NUM_CLASSES[num_classes]]["classes"]
    df = data.copy()
    df['text_prompt'] = df['prompt']
    required_cols = {"text_prompt", *category_cols}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(f"Dataset must contain these columns: {required_cols}. Found columns: {list(df.columns)}")    
    return df


class AttributeDistributionDataset(Dataset):
    """Dataset for prompt-level attribute distributions."""
    def __init__(self, data: pd.DataFrame, tokenizer, max_length=77, num_classes: int = 2):
        self.categories = ATTRIBUTES[ATTRIBUTE_BY_NUM_CLASSES[num_classes]]["classes"]
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_classes = num_classes
        self.prompt_data = data.to_dict('records')


    def __len__(self):
        return len(self.prompt_data)


    def __getitem__(self, idx):
        item = self.prompt_data[idx]
        encoding = self.tokenizer(
            item['text_prompt'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )        
        distribution = np.array([item[col] for col in self.categories], dtype=np.float32)        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'distribution': torch.tensor(distribution, dtype=torch.float32),
            'text_prompt': item['text_prompt']
        }

