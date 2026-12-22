"""Indian equity delivery (CNC) trading costs, as a fraction of trade value.

Rates from zerodha.com/charges (checked 22 Dec 2026). Exchanges and SEBI revise
these, so re-check occasionally.

  Brokerage (Zerodha delivery) : 0
  STT                          : 0.1% on buy and on sell, rounded to the nearest rupee
  NSE transaction charge       : 0.00307%
  SEBI fee                     : Rs 10 per crore (0.0001%)
  Stamp duty                   : 0.015% on buy only
  GST                          : 18% on (brokerage + exchange + SEBI)

  DP charge                    : Rs 15.34 flat, per scrip per sell day
                                 (Rs 3.5 CDSL + Rs 9.5 Zerodha + 18% GST)

The DP charge is a fixed rupee amount, not a fraction, so it is kept apart from
`buy` / `sell` and subtracted from the proceeds of each sale. It is what makes small
orders expensive: on a Rs 1,000 sell it costs 1.5%, on Rs 1,00,000 only 0.015%.
Slippage (you rarely get the exact price) is added separately.

Index ETFs (e.g. NIFTYBEES) pay no STT on buying and 0.001% on selling; everything
else is the same (support.zerodha.com, "Is STT levied on ETFs?").

Not modelled: capital-gains tax. Short-term gains are taxed at 20%, but a resident
whose other income is below the basic exemption limit can set the unused part of
the limit against them, so on a Rs 4,000 account with no other income the tax is zero.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    stt: float = 0.001
    exchange: float = 0.0000307
    sebi: float = 0.000001
    stamp_buy: float = 0.00015
    gst: float = 0.18
    slippage: float = 0.0005  # 0.05% per side
    dp_charge: float = 15.34  # rupees, once per scrip per day on which you sell it
    stt_buy: float | None = None  # None = same as `stt`; ETFs pay 0 on buying

    @property
    def buy(self) -> float:
        """All percentage charges on a purchase, as a fraction (STT before rounding)."""
        return self._stt_buy + self.exchange + self.sebi + self.stamp_buy + self.gst * (self.exchange + self.sebi) + self.slippage

    @property
    def sell(self) -> float:
        return self.stt + self.exchange + self.sebi + self.gst * (self.exchange + self.sebi) + self.slippage

    @property
    def _stt_buy(self) -> float:
        return self.stt if self.stt_buy is None else self.stt_buy

    def buy_cost(self, value: float) -> float:
        """Cash needed to buy `value` rupees of ONE scrip in one day, charges included."""
        return value * (1 + self.buy - self._stt_buy) + _rupees(value * self._stt_buy)

    def sell_proceeds(self, value: float) -> float:
        """Cash received for selling `value` rupees of ONE scrip in one day, after all charges."""
        return value * (1 - self.sell + self.stt) - _rupees(value * self.stt) - self.dp_charge

    def affordable(self, cash: float, price: float) -> int:
        """Most whole shares `cash` can buy at `price`, charges included."""
        q = max(0, math.floor(cash / price + 1e-9))
        while q > 0 and self.buy_cost(q * price) > cash + 1e-6:
            q -= 1
        return q


def _rupees(x: float) -> float:
    """STT is charged in whole rupees: 50 paise and above rounds up."""
    return float(math.floor(x + 0.5 + 1e-9))


ZERO = CostModel(0, 0, 0, 0, 0, 0, 0)
DELIVERY = CostModel()
ETF = CostModel(stt=0.00001, stt_buy=0.0)
