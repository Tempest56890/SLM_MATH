from math_verify import parse, verify

def is_correct(gold: str, pred: str) -> bool:
        if gold is None or pred is None:
            return False

        gold = gold.strip()
        print('gold.strip(): '+str(gold))
        pred = pred.strip()
        print('pred.strip(): '+str(pred))

        try:
            g = parse(gold)
            print('parse(gold): '+str(g))
            # print(type(g))
            print('parse(gold) == []: ' + str(g == []))
            p = parse(pred)
            print('parse(pred): '+str(p))
            print('verify(g, p): '+str(verify(g, p)))
            return bool(verify(g, p))
        except Exception:
            pass

        # fallback: 简单字符串比较
        return gold == pred

print('================================')
gold = "\\boxed{[0,+\\infty)}"
pred = "$[0,+\\infty)$"
print('is_correct(gold, pred): '+str(is_correct(gold, pred)))
print('gold == pred: '+str(gold == pred))
print('================================')
gold = "收敛"
pred = "收敛"
print('is_correct(gold, pred): '+str(is_correct(gold, pred)))
print('gold == pred: '+str(gold == pred))