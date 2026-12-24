| model | runs | API calls | input tokens | (cached) | output tokens | list-price cost (USD) |
|---|---|---|---|---|---|---|
| anthropic-gw/claude-haiku-5-5 | 1 | 96 | 237,694 | 125,729 | 1,275 | 0.0131 |
| anthropic-gw/claude-sonnet-5-5 | 1 | 96 | 9,552 | 0 | 937 | 0.0285 |
| claude-cli/claude-haiku-4-5 | 3 | 98 | 55,016 | 0 | 2,029 | 0.0652 |
| claude-cli/claude-haiku-5-5 | 2 | 97 | 70,130 | 0 | 7,098 | 0.0107 |
| claude-cli/claude-sonnet-5-5 | 2 | 192 | 131,016 | 0 | 1,763 | 0.2797 |
| deepseek/deepseek-flash | 2 | 96 | 10,983 | 0 | 11,804 | 0.0175 |
| deepseek/deepseek-v4-pro | 39 | 41,739 | 27,017,149 | 22,742,912 | 6,906,264 | 33.9968 |
| openai/gpt-4.1 | 2 | 96 | 8,751 | 0 | 435 | 0.0210 |
| openai/gpt-5.4 | 1 | 3 | 285 | 0 | 134 | 0.0027 |
| openai/gpt-5.4-mini | 1 | 3 | 285 | 0 | 105 | 0.0007 |
| openai/gpt-6-luna | 1 | 3 | 285 | 0 | 133 | 0.0001 |
| openai/gpt-6.1-sol | 28 | 44,906 | 30,642,025 | 4,373 | 303,762 | 64.3134 |
| openai/gpt-6.1-sol-healthcare | 9 | 1,822 | 592,188 | 3,118 | 17,967 | 2.7162 |
| **total** | 92 | 89,247 | 58,775,359 | 22,876,132 | 7,253,706 | 101.4654 |

Dictionary and BERT experiments use no LLM tokens. Output tokens include thinking tokens where a model bills them.
