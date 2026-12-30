"""
Base Strategy Engine

Provides common functionality for all strategy engines:
- Position management
- Order execution
- Stop-loss and profit target monitoring
- Database integration
"""
import logging
import sys
import os
from datetime import datetime
from typing import Optional, Dict, List
from dataclasses import dataclass

from falcon_core import DatabaseManager, prices
from falcon_trader import risk_gate
from falcon_trader.risk_limits import KillSwitch
from falcon_trader.symbol_state import load_symbol_state
from falcon_trader.trading_guards import CooldownPolicy, check_cooldown
from falcon_trader.orchestrator.utils.data_structures import Position
from falcon_trader.orchestrator.utils.db_values import as_datetime, as_price, as_quantity

logger = logging.getLogger(__name__)


@dataclass
class TradeSignal:
    """Trade signal from strategy engine"""
    symbol: str
    action: str  # 'BUY', 'SELL', 'HOLD'
    quantity: int
    price: float
    reason: str
    stop_loss: Optional[float] = None
    profit_target: Optional[float] = None
    confidence: float = 0.0
    metadata: Optional[Dict] = None


@dataclass
class ExecutionResult:
    """Result of trade execution"""
    success: bool
    trade_id: Optional[int] = None
    symbol: str = ""
    action: str = ""
    quantity: int = 0
    price: float = 0.0
    pnl: float = 0.0
    reason: str = ""
    error: Optional[str] = None
    timestamp: datetime = None


class BaseStrategyEngine:
    """
    Base class for all strategy engines

    Provides common functionality:
    - Database interaction
    - Position tracking
    - Order execution
    - Stop-loss and profit target monitoring
    """

    def __init__(self, config: dict, db_manager: Optional[DatabaseManager] = None):
        """
        Initialize strategy engine

        Args:
            config: Configuration dictionary
            db_manager: Optional DatabaseManager instance (creates one if not provided)
        """
        self.config = config
        self.strategy_name = self.__class__.__name__.replace('Engine', '').lower()

        # Initialize database manager
        if db_manager:
            self.db = db_manager
        else:
            db_config = {'db_type': 'sqlite', 'db_path': 'paper_trading.db'}
            self.db = DatabaseManager(db_config)

        # Get routing config
        self.routing_config = config.get('routing', {})
        self.min_stop_buffer = self.routing_config.get('min_stop_loss_buffer', 0.05)

        # Per-symbol churn limits, driven from the orchestrator config
        # (falcon-trader#24). Thresholds live in config, not in the code.
        self.cooldown_policy = CooldownPolicy.from_config(config.get('cooldown'))

        # The same kill switch the paper bot honors. Until now it guarded only
        # PaperTradingBot.place_order -- the dashboard's order ticket -- while
        # this engine, which places every automated entry, ignored it. So a
        # halt stopped manual orders and let the orchestrator keep buying.
        self.kill_switch = KillSwitch()
        self.risk_limits = risk_gate.load_limits(self.config.get('risk_limits'))

    def get_position(self, symbol: str) -> Optional[Position]:
        """
        Get current position for symbol

        Args:
            symbol: Stock symbol

        Returns:
            Position object or None
        """
        result = self.db.execute(
            "SELECT * FROM positions WHERE symbol = %s AND quantity > 0",
            (symbol,),
            fetch='one'
        )

        if not result:
            return None

        # Handle sqlite3.Row which doesn't have .get() method
        try:
            stop_loss = result['stop_loss'] if result['stop_loss'] else 0.0
        except (KeyError, IndexError):
            stop_loss = 0.0

        try:
            profit_target = result['profit_target'] if result['profit_target'] else 0.0
        except (KeyError, IndexError):
            profit_target = 0.0

        try:
            strategy = result['strategy'] if result['strategy'] else self.strategy_name
        except (KeyError, IndexError):
            strategy = self.strategy_name

        # Coerced at this boundary so no engine ever meets a Decimal or an
        # already-parsed datetime. PostgreSQL returns numeric as Decimal and
        # timestamp as datetime; fromisoformat() on the latter raised
        # "argument must be str" for every position, so this method never
        # returned and nothing evaluated a stop or a target for the whole
        # book (falcon-trader#48).
        return Position(
            symbol=result['symbol'],
            quantity=as_quantity(result['quantity']),
            entry_price=as_price(result['entry_price']),
            current_price=as_price(result['entry_price']),  # Will be updated
            stop_loss=as_price(stop_loss),
            profit_target=as_price(profit_target),
            strategy=strategy,
            entry_timestamp=as_datetime(result['entry_date']) or datetime.now(),
        )

    def get_account_balance(self) -> float:
        """Get current cash balance"""
        result = self.db.execute(
            "SELECT cash FROM account LIMIT 1",
            fetch='one'
        )
        return float(result['cash']) if result else 0.0

    def risk_per_trade(self) -> Optional[float]:
        """Dollars risked per trade (1R), or None to size by percentage.

        FALCON_RISK_PER_TRADE overrides the config so an operator can change
        size without a rebuild.
        """
        raw = os.getenv('FALCON_RISK_PER_TRADE')
        if raw is None:
            raw = (self.config.get('risk') or {}).get('per_trade_dollars')
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def calculate_position_size(self, symbol: str, price: float,
                               max_allocation: float = 0.25,
                               stop_loss: Optional[float] = None) -> int:
        """Shares to buy: risk-based when a stop is known, else percentage.

        Risk-based means one position loses the same amount as any other if it
        is stopped out: quantity = risk_dollars / (entry - stop). Percentage of
        cash sizes by conviction in the *account*, not in the trade, so a tight
        stop and a wide one risked wildly different amounts -- 20-25% of the
        book on every name.

        The percentage still applies as a ceiling: a stop 1% away would
        otherwise buy the whole account's worth of one symbol. Nothing may
        exceed available cash.

        Args:
            symbol: Stock symbol
            price: Current price
            max_allocation: Ceiling, as a fraction of cash
            stop_loss: Entry stop, when the caller has computed one

        Returns:
            Number of shares to buy
        """
        if price <= 0:
            return 0

        # Size from quantized prices: a stop of 32.17649999 is not a real
        # stop, and the risk per share it implies is not a real number.
        price = prices.to_float(price)
        if stop_loss is not None:
            stop_loss = prices.to_float(stop_loss)

        cash = self.get_account_balance()
        ceiling = int(cash * max_allocation / price)
        risk = self.risk_per_trade()

        if risk is not None and stop_loss is not None and 0 < stop_loss < price:
            per_share_risk = price - stop_loss
            quantity = int(risk / per_share_risk)
            quantity = min(quantity, ceiling)
        else:
            if risk is not None:
                logger.warning(
                    "[SIZE] %s: no usable stop (%s) for risk-based sizing; "
                    "falling back to %.0f%% of cash",
                    symbol, stop_loss, max_allocation * 100,
                )
            quantity = ceiling

        quantity = min(quantity, int(cash / price))
        return max(quantity, 0)

    def execute_buy(self, symbol: str, quantity: int, price: float,
                   stop_loss: float, profit_target: float,
                   reason: str = "") -> ExecutionResult:
        """
        Execute a buy order

        Args:
            symbol: Stock symbol
            quantity: Number of shares
            price: Entry price
            stop_loss: Stop-loss price
            profit_target: Profit target price
            reason: Reason for trade

        Returns:
            ExecutionResult with trade details
        """
        try:
            # Kill switch first: a halt means no new risk, whatever the churn
            # state. Buys only -- execute_sell is deliberately not gated, since a
            # halt that also blocked exits would trap the book in open positions.
            if not self.kill_switch.is_trading_enabled():
                reason = self.kill_switch.reason() or "trading halted"
                print(f"  [HALTED] {symbol}: {reason}")
                return ExecutionResult(
                    success=False,
                    symbol=symbol,
                    error=f"trading_halted: {reason}",
                )

            # Churn gate (falcon-trader#24). The only prior check was for a
            # *simultaneous* duplicate position below -- once a position closed,
            # the symbol was re-eligible on the very next cycle, which is how
            # CDXS and PCVX were re-bought at a higher price hours after being
            # sold at a loss.
            state = load_symbol_state(self.db, symbol)
            cooldown = check_cooldown(
                symbol,
                self.cooldown_policy,
                last_exit_at=state.last_exit_at,
                loss_streak=state.loss_streak,
                round_trips_today=state.round_trips_today,
            )
            if not cooldown.allowed:
                print(f"  [BLOCKED] {symbol}: {cooldown.message}")
                return ExecutionResult(
                    success=False,
                    symbol=symbol,
                    error=f"{cooldown.reason}: {cooldown.message}",
                )

            # Pre-trade limits (FAL-52): daily loss, open positions, position
            # size, gross exposure, minimum price.
            limit = risk_gate.check_buy(self.db, symbol, quantity, price,
                                        getattr(self, 'risk_limits', None))
            if not limit.allowed:
                print(f"  [BLOCKED] {symbol}: {limit.message}")
                return ExecutionResult(
                    success=False,
                    symbol=symbol,
                    error=f"{limit.reason}: {limit.message}",
                )

            # Check if we already have a position
            existing = self.get_position(symbol)
            if existing:
                return ExecutionResult(
                    success=False,
                    symbol=symbol,
                    error=f"Already have position in {symbol}"
                )

            # One quantized price for the fill, the stored row, the stop and
            # the target, so the cost debited and the price recorded cannot
            # disagree in the fourth decimal.
            price = prices.to_float(price)
            stop_loss = prices.to_float(stop_loss) if stop_loss is not None else None
            profit_target = prices.to_float(profit_target) if profit_target is not None else None

            # Check if we have enough cash
            cost = float(prices.notional(price, quantity))
            cash = self.get_account_balance()

            if cost > cash:
                return ExecutionResult(
                    success=False,
                    symbol=symbol,
                    error=f"Insufficient funds: need ${cost:.2f}, have ${cash:.2f}"
                )

            # Insert order record
            self.db.execute("""
                INSERT INTO orders (
                    symbol, side, quantity, price, timestamp,
                    strategy, reason
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (
                symbol, 'BUY', quantity, price,
                datetime.now().isoformat(),
                self.strategy_name, reason
            ))

            # Insert or update position
            self.db.execute("""
                INSERT INTO positions (
                    symbol, quantity, entry_price, entry_date,
                    stop_loss, profit_target, strategy, last_updated
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT(symbol) DO UPDATE SET
                    -- Recompute the blended entry price. Incrementing quantity
                    -- while leaving entry_price at the first fill made avgPrice
                    -- wrong for every scaled-in position (falcon-trader#22).
                    entry_price = (
                        (positions.entry_price * positions.quantity)
                        + (excluded.entry_price * excluded.quantity)
                    ) / (positions.quantity + excluded.quantity),
                    quantity = positions.quantity + excluded.quantity,
                    last_updated = %s
            """, (
                symbol, quantity, price, datetime.now().isoformat(),
                stop_loss, profit_target, self.strategy_name,
                datetime.now().isoformat(),
                datetime.now().isoformat()
            ))

            # Debit cash atomically (falcon-trader#22). This was a
            # read-modify-write with no WHERE clause, racing the Flask thread
            # and the paper bot -- interleaved debits were simply lost, and the
            # missing WHERE meant it rewrote every row if more than one existed.
            # RETURNING rather than a row count -- DatabaseManager.execute
            # returns lastrowid on SQLite and rowcount on Postgres, so a count
            # comparison silently never fires on SQLite.
            debited = self.db.execute(
                """UPDATE account
                      SET cash = cash - %s, last_updated = %s
                    WHERE id = (SELECT id FROM account ORDER BY id LIMIT 1)
                      AND cash >= %s
                RETURNING cash""",
                (cost, datetime.now().isoformat(), cost),
                fetch='one',
            )
            if not debited:
                return ExecutionResult(
                    success=False,
                    symbol=symbol,
                    error=(
                        f"Insufficient funds for {quantity} {symbol} at "
                        f"${price:,.4f} (lost the race for ${cost:,.2f})"
                    ),
                )

            return ExecutionResult(
                success=True,
                symbol=symbol,
                action='BUY',
                quantity=quantity,
                price=price,
                reason=reason,
                timestamp=datetime.now()
            )

        except Exception as e:
            return ExecutionResult(
                success=False,
                symbol=symbol,
                action='BUY',
                error=str(e)
            )

    def execute_sell(self, symbol: str, quantity: int, price: float,
                    reason: str = "") -> ExecutionResult:
        """
        Execute a sell order

        Args:
            symbol: Stock symbol
            quantity: Number of shares
            price: Exit price
            reason: Reason for trade

        Returns:
            ExecutionResult with trade details
        """
        try:
            # Check if we have a position
            position = self.get_position(symbol)
            if not position:
                return ExecutionResult(
                    success=False,
                    symbol=symbol,
                    error=f"No position in {symbol}"
                )

            # Adjust quantity if needed
            if quantity > position.quantity:
                quantity = position.quantity

            # Calculate P&L in integer mills. entry_price comes back from
            # PostgreSQL as Decimal and price arrives as float, and subtracting
            # one from the other raised TypeError (falcon-core#39).
            pnl = prices.pnl(position.entry_price, price, quantity)
            print(f"[P&L] {symbol}: sold {quantity} @ ${prices.quantize(price)}, "
                  f"entry @ ${prices.quantize(position.entry_price)}, P&L: ${pnl}")

            # Insert order record with P&L
            self.db.execute("""
                INSERT INTO orders (
                    symbol, side, quantity, price, timestamp,
                    strategy, reason, pnl
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                symbol, 'SELL', quantity, price,
                datetime.now().isoformat(),
                self.strategy_name, reason, pnl
            ))

            # Update position
            new_quantity = position.quantity - quantity
            if new_quantity == 0:
                # Close position
                self.db.execute(
                    "DELETE FROM positions WHERE symbol = %s",
                    (symbol,)
                )
            else:
                # Reduce position
                self.db.execute(
                    "UPDATE positions SET quantity = %s, last_updated = %s WHERE symbol = %s",
                    (new_quantity, datetime.now().isoformat(), symbol)
                )

            # Credit proceeds atomically (falcon-trader#22).
            proceeds = quantity * price
            self.db.execute(
                """UPDATE account
                      SET cash = cash + %s, last_updated = %s
                    WHERE id = (SELECT id FROM account ORDER BY id LIMIT 1)""",
                (proceeds, datetime.now().isoformat()),
            )

            return ExecutionResult(
                success=True,
                symbol=symbol,
                action='SELL',
                quantity=quantity,
                price=price,
                pnl=pnl,
                reason=reason,
                timestamp=datetime.now()
            )

        except Exception as e:
            return ExecutionResult(
                success=False,
                symbol=symbol,
                action='SELL',
                error=str(e)
            )

    def check_stop_loss(self, position: Position, current_price: float) -> bool:
        """
        Check if stop-loss should trigger

        Args:
            position: Position object
            current_price: Current market price

        Returns:
            True if stop-loss triggered
        """
        # Compared as integers: a stop and a price that render the same are
        # the same number, so a position does not stop out on float noise in
        # the seventeenth digit.
        if position.stop_loss is None:
            return False
        stop = prices.to_mills(position.stop_loss)
        return stop > 0 and prices.to_mills(current_price) <= stop

    def check_profit_target(self, position: Position, current_price: float) -> bool:
        """
        Check if profit target reached

        Args:
            position: Position object
            current_price: Current market price

        Returns:
            True if profit target reached
        """
        if position.profit_target is None:
            return False
        target = prices.to_mills(position.profit_target)
        return target > 0 and prices.to_mills(current_price) >= target

    def generate_signal(self, symbol: str, market_data: Dict) -> TradeSignal:
        """
        Generate trade signal (must be implemented by subclass)

        Args:
            symbol: Stock symbol
            market_data: Market data dict with price, volume, indicators

        Returns:
            TradeSignal object
        """
        raise NotImplementedError("Subclass must implement generate_signal()")

    def execute_signal(self, signal: TradeSignal) -> ExecutionResult:
        """
        Execute a trade signal

        Args:
            signal: TradeSignal object

        Returns:
            ExecutionResult
        """
        if signal.action == 'BUY':
            return self.execute_buy(
                signal.symbol,
                signal.quantity,
                signal.price,
                signal.stop_loss or 0.0,
                signal.profit_target or 0.0,
                signal.reason
            )
        elif signal.action == 'SELL':
            return self.execute_sell(
                signal.symbol,
                signal.quantity,
                signal.price,
                signal.reason
            )
        else:  # HOLD
            return ExecutionResult(
                success=True,
                symbol=signal.symbol,
                action='HOLD',
                reason=signal.reason
            )

    def monitor_position(self, symbol: str, current_price: float) -> Optional[TradeSignal]:
        """
        Monitor position for stop-loss or profit target

        Args:
            symbol: Stock symbol
            current_price: Current market price

        Returns:
            TradeSignal if action needed, None otherwise
        """
        position = self.get_position(symbol)
        if not position:
            return None

        position.update_current_price(current_price)

        # Check stop-loss
        if self.check_stop_loss(position, current_price):
            return TradeSignal(
                symbol=symbol,
                action='SELL',
                quantity=position.quantity,
                price=current_price,
                reason=f"Stop-loss triggered at ${current_price:.2f}"
            )

        # Check profit target
        if self.check_profit_target(position, current_price):
            return TradeSignal(
                symbol=symbol,
                action='SELL',
                quantity=position.quantity,
                price=current_price,
                reason=f"Profit target reached at ${current_price:.2f}"
            )

        return None

    def get_strategy_name(self) -> str:
        """Get strategy name"""
        return self.strategy_name
